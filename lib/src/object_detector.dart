part of '../object_detection.dart';

/// On-device object detection using MediaPipe TFLite models.
///
/// Wraps a single TFLite object-detection model and runs it inside a background
/// isolate so the UI thread is never blocked during inference.
///
/// ## Usage
///
/// ```dart
/// // One-step construction
/// final detector = await ObjectDetector.create();
///
/// // Or two-step, if you need to configure between construction and init
/// final detector = ObjectDetector();
/// await detector.initialize();
///
/// // Detect objects with default options (score threshold 0.5)
/// final detections = await detector.detect(imageBytes);
///
/// // Or customize per call
/// final detections = await detector.detect(
///   imageBytes,
///   options: const ObjectDetectorOptions(scoreThreshold: 0.3, maxResults: 5),
/// );
///
/// for (final obj in detections) {
///   print('${obj.categoryName}: ${obj.score.toStringAsFixed(2)}');
/// }
///
/// // Clean up when done
/// await detector.dispose();
/// ```
///
/// ## Lifecycle
///
/// 1. Create instance with `ObjectDetector()`
/// 2. Call [initialize] to load the TFLite model
/// 3. Check [isReady] to verify the model is loaded
/// 4. Call [detect] to analyze images
/// 5. Call [dispose] when done to free resources
class ObjectDetector {
  /// Cache-invalidation key for consumers that persist detection results.
  ///
  /// Bump this when detection output could change for the same input bytes.
  /// For example, on model file swaps, threshold changes, preprocessing changes,
  /// or postprocessing / coordinate-space changes.
  static const String modelVersion = '1.0.1';

  /// Creates a new object detector instance.
  ///
  /// The detector is not ready for use until you call [initialize].
  ObjectDetector();

  /// Creates and initializes an object detector in one step.
  ///
  /// Convenience factory that combines [ObjectDetector.new] and [initialize].
  /// Accepts the same parameters as [initialize].
  ///
  /// Example:
  /// ```dart
  /// final detector = await ObjectDetector.create();
  ///
  /// // Equivalent to:
  /// final detector = ObjectDetector();
  /// await detector.initialize();
  /// ```
  static Future<ObjectDetector> create({
    ObjectDetectionModel model = ObjectDetectionModel.efficientDetLite0,
    PerformanceConfig performanceConfig = const PerformanceConfig(),
    bool useCompiledModel = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
    ObjectModels? models,
  }) async {
    final detector = ObjectDetector();
    await detector.initialize(
      model: model,
      performanceConfig: performanceConfig,
      useCompiledModel: useCompiledModel,
      accelerators: accelerators,
      precision: precision,
      models: models,
    );
    return detector;
  }

  /// The model files [initialize] loads for these options, in load order.
  ///
  /// Use it to download exactly what a configuration needs ahead of time:
  ///
  /// ```dart
  /// final models = ObjectModels.download();
  /// await models.download(ObjectDetector.modelFilesFor());
  /// await detector.initialize(models: models);
  /// ```
  static List<String> modelFilesFor({
    ObjectDetectionModel model = ObjectDetectionModel.efficientDetLite0,
  }) => [_nameFor(model)];

  _ObjectDetectorWorker? _worker;

  /// Returns true if the model is loaded and ready for inference.
  bool get isReady => _worker?.isReady ?? false;

  /// Loads the object detection model and prepares the interpreter for
  /// inference in a background isolate.
  ///
  /// Must be called before running any detections.
  /// Calling [initialize] twice without [dispose] throws [StateError].
  ///
  /// The [model] argument specifies which TFLite model variant to load.
  /// The [performanceConfig] parameter controls hardware acceleration on the
  /// [Interpreter] path:
  /// - iOS: Metal GPU delegate (auto)
  /// - Android/macOS/Linux/Windows: XNNPACK (auto)
  ///
  /// Set [useCompiledModel] to run on the LiteRT Next [CompiledModel] engine
  /// instead. That path ignores [performanceConfig] and is configured through
  /// [accelerators] (default: try GPU, fall back to CPU) and [precision]. It is
  /// substantially faster than XNNPACK wherever a GPU is available, and it is
  /// the forward-looking API: the interpreter GPU/Metal/CoreML delegates are
  /// deprecated in `flutter_litert` and slated for removal in 4.0.0.
  ///
  /// [models] says where the model files come from. Null uses
  /// [ObjectModels.bundled]: the files the app bundled with
  /// `dart run object_detection:download_models`. Only the file this
  /// configuration needs ([modelFilesFor]) is loaded. A file that cannot be
  /// loaded throws an [ObjectModelException].
  ///
  /// Example:
  /// ```dart
  /// // Default: Interpreter + platform delegate.
  /// await detector.initialize();
  ///
  /// // LiteRT Next, GPU with automatic CPU fallback.
  /// await detector.initialize(useCompiledModel: true);
  ///
  /// // LiteRT Next, pinned to CPU.
  /// await detector.initialize(
  ///   useCompiledModel: true,
  ///   accelerators: {Accelerator.cpu},
  /// );
  /// ```
  Future<void> initialize({
    ObjectDetectionModel model = ObjectDetectionModel.efficientDetLite0,
    PerformanceConfig performanceConfig = const PerformanceConfig(),
    bool useCompiledModel = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
    ObjectModels? models,
  }) async {
    if (isReady) {
      throw StateError('ObjectDetector already initialized');
    }

    final worker = _ObjectDetectorWorker();

    try {
      _registerModelLicences();
      final provider = models ?? ObjectModels.bundled();
      final modelBytes = await provider.load(_nameFor(model));

      await worker.initialize(
        modelBytes: modelBytes,
        model: model,
        performanceConfig: performanceConfig,
        useCompiledModel: useCompiledModel,
        accelerators: accelerators,
        precision: precision,
      );

      _worker = worker;
    } catch (_) {
      if (worker.isReady) {
        // Graceful: let the detection isolate free its native model instead of
        // being force-killed mid-cleanup (the init-failure path leaked it).
        await worker.disposeGracefully();
      }
      rethrow;
    }
  }

  /// Detects objects in encoded image bytes.
  ///
  /// The [imageBytes] parameter should contain encoded image data
  /// (JPEG, PNG, etc.). For pre-decoded [cv.Mat] input, use
  /// [detectFromMat] instead.
  ///
  /// Returns a [List] of [DetectedObject] sorted by descending score.
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  /// Throws [FormatException] if the image bytes cannot be decoded.
  Future<List<DetectedObject>> detect(
    Uint8List imageBytes, {
    ObjectDetectorOptions options = ObjectDetectorOptions.defaults,
  }) async {
    _requireReady();
    _validateOptions(options);
    final List<dynamic> result;
    try {
      result = await _sendDetectionRequest<List<dynamic>>('detect', {
        'bytes': TransferableTypedData.fromList([imageBytes]),
        'options': options.toMap(),
      });
    } catch (e) {
      rethrowOrFormatException(e, imageBytes);
    }
    return _deserializeResults(result);
  }

  static void _validateOptions(ObjectDetectorOptions options) {
    if (options.categoryAllowlist.isNotEmpty &&
        options.categoryDenylist.isNotEmpty) {
      throw ArgumentError(
        'categoryAllowlist and categoryDenylist are mutually exclusive. '
        'Pass at most one.',
      );
    }
  }

  /// Detects objects in an image file at [path].
  ///
  /// Convenience wrapper that reads the file and calls [detect].
  /// Not available on Flutter Web (uses `dart:io`).
  Future<List<DetectedObject>> detectFromFilepath(
    String path, {
    ObjectDetectorOptions options = ObjectDetectorOptions.defaults,
  }) async {
    final bytes = await File(path).readAsBytes();
    return detect(bytes, options: options);
  }

  /// Detects objects in a pre-decoded [cv.Mat] image.
  ///
  /// The Mat is NOT disposed by this method. The caller is responsible for disposal.
  /// Accepts a non-continuous Mat, such as the view `mat.region(...)` returns.
  /// `Mat.data` ignores row stride, so such a Mat is packed into a continuous
  /// copy before its bytes are read; passing a cropped view is safe and needs
  /// no `.clone()` at the call site. The supplied Mat is left untouched.
  ///
  Future<List<DetectedObject>> detectFromMat(
    cv.Mat image, {
    ObjectDetectorOptions options = ObjectDetectorOptions.defaults,
  }) {
    _requireReady();
    final f = _extractMatFields(image);
    return detectFromMatBytes(
      f.data,
      width: f.width,
      height: f.height,
      matType: f.matType,
      options: options,
    );
  }

  /// Detects objects from raw pixel bytes without constructing a [cv.Mat] first.
  ///
  /// The bytes are transferred via zero-copy [TransferableTypedData] and the
  /// Mat is reconstructed inside the background isolate.
  ///
  /// Parameters:
  /// - [bytes]: Raw pixel data (e.g. BGR, BGRA)
  /// - [width]: Image width in pixels
  /// - [height]: Image height in pixels
  /// - [matType]: OpenCV MatType value (default: CV_8UC3 = 16 for BGR)
  Future<List<DetectedObject>> detectFromMatBytes(
    Uint8List bytes, {
    required int width,
    required int height,
    int matType = 16,
    ObjectDetectorOptions options = ObjectDetectorOptions.defaults,
  }) async {
    _requireReady();
    _validateOptions(options);
    final List<dynamic> result = await _sendDetectionRequest<List<dynamic>>(
      'detectMat',
      {
        'bytes': TransferableTypedData.fromList([bytes]),
        'width': width,
        'height': height,
        'matType': matType,
        'options': options.toMap(),
      },
    );
    return _deserializeResults(result);
  }

  /// Detects objects directly from a [CameraFrame] produced by
  /// [prepareCameraFrame].
  ///
  /// The frame's YUV→BGR colour conversion and any optional rotation happen
  /// inside the detection isolate.
  Future<List<DetectedObject>> detectFromCameraFrame(
    CameraFrame frame, {
    ObjectDetectorOptions options = ObjectDetectorOptions.defaults,
    int? maxDim,
  }) async {
    _requireReady();
    _validateOptions(options);
    final List<dynamic> result = await _sendDetectionRequest<List<dynamic>>(
      'detectCameraFrame',
      _cameraFrameFields(frame, {'options': options.toMap(), 'maxDim': maxDim}),
    );
    return _deserializeResults(result);
  }

  /// One-call wrapper for live camera streams.
  ///
  /// Takes a `CameraImage`-shaped object directly (any object exposing
  /// `width`, `height`, and `planes` with `bytes` / `bytesPerRow` /
  /// `bytesPerPixel`) and runs YUV packing, colour conversion, rotation,
  /// and downscale in the detection isolate, all off the UI thread.
  ///
  /// [isBgra] selects BGRA vs. RGBA for the desktop single-plane path; ignored
  /// for YUV input (Android/iOS). When omitted, the byte order is read from the
  /// frame's `format.raw`: `'BGRA'` (camera_desktop 2.x and 3.x on every
  /// desktop platform) or 1111970369 (camera_avfoundation on iOS) selects
  /// BGRA, and `'RGBA'` (camera_desktop 1.x on Linux and Windows) or
  /// `'rgba8888'` (camera_web) selects RGBA. Any other value falls back to
  /// BGRA on macOS and RGBA elsewhere. Only pass this explicitly if you are
  /// using a non-standard camera plugin that delivers a different format.
  Future<List<DetectedObject>> detectFromCameraImage(
    Object cameraImage, {
    ObjectDetectorOptions options = ObjectDetectorOptions.defaults,
    CameraFrameRotation? rotation,
    bool? isBgra,
    int? maxDim,
  }) async {
    _requireReady();
    final frame = prepareCameraFrameFromImage(
      cameraImage,
      rotation: rotation,
      isBgra: isBgra,
    );
    if (frame == null) return const <DetectedObject>[];
    return detectFromCameraFrame(frame, options: options, maxDim: maxDim);
  }

  /// Releases all resources held by the detector.
  ///
  /// After calling dispose, you must call [initialize] again before
  /// running any detections.
  Future<void> dispose() async {
    // Flip ready-state synchronously (before any await) so an un-awaited
    // dispose() immediately reports not-ready: a later call throws StateError
    // via the _requireReady guard, and a second dispose() is a no-op rather
    // than disposing the same worker twice.
    final worker = _worker;
    _worker = null;
    if (worker != null && worker.isReady) {
      // Graceful shutdown: await the isolate's dispose ack before force-killing
      // so it can free its native TFLite interpreter instead of being reaped
      // mid-cleanup by Isolate.kill(priority: immediate).
      await worker.disposeGracefully();
    }
  }

  void _requireReady() {
    if (!isReady) {
      throw StateError(
        'ObjectDetector not initialized. Call initialize() before using.',
      );
    }
  }

  Future<T> _sendDetectionRequest<T>(
    String operation,
    Map<String, dynamic> params,
  ) => _worker!.sendRequest<T>(operation, params);

  static List<DetectedObject> _deserializeResults(List<dynamic> result) =>
      result
          .map(
            (m) => DetectedObject.fromMap(Map<String, dynamic>.from(m as Map)),
          )
          .toList();

  static Uint8List _extractBytes(dynamic message) =>
      (message['bytes'] as TransferableTypedData).materialize().asUint8List();

  /// Reconstructs a [cv.Mat] from raw bytes WITHOUT the boxed, double-copy
  /// `cv.Mat.fromList` path (it takes a `List<num>`, boxing every byte and
  /// copying twice, ~100x slower for full frames). Allocates once with
  /// `Mat.create` and bulk-copies into the Mat's contiguous native data view.
  static cv.Mat _matFromBytes(
    int rows,
    int cols,
    cv.MatType type,
    Uint8List bytes,
  ) {
    final mat = cv.Mat.create(rows: rows, cols: cols, type: type);
    mat.data.setRange(0, bytes.length, bytes);
    return mat;
  }

  static cv.Mat _matFromMessage(Map message, Uint8List bytes) {
    final int width = message['width'] as int;
    final int height = message['height'] as int;
    final int matTypeValue = message['matType'] as int;
    return _matFromBytes(height, width, cv.MatType(matTypeValue), bytes);
  }

  /// Builds the isolate-request field map for a [CameraFrame] payload, merged
  /// with any [extra] per-op fields.
  Map<String, dynamic> _cameraFrameFields(
    CameraFrame frame,
    Map<String, dynamic> extra,
  ) => {
    'bytes': TransferableTypedData.fromList([frame.bytes]),
    'width': frame.width,
    'height': frame.height,
    'strideCols': frame.strideCols,
    'conversion': frame.conversion.index,
    'rotation': frame.rotation?.index,
    ...extra,
  };

  /// Decodes a [CameraFrame] message into a 3-channel BGR [cv.Mat] inside the
  /// detection isolate. Op ordering is tuned to keep big buffers small.
  ///
  /// Throws a [StateError] when the frame has no pixels, or is so thin that
  /// scaling it to `maxDim` would make its short side 0 pixels.
  static cv.Mat _matFromCameraFrameMessage(Map message, Uint8List bytes) {
    final int width = message['width'] as int;
    final int height = message['height'] as int;
    final int strideCols = message['strideCols'] as int;
    final conversion =
        CameraFrameConversion.values[message['conversion'] as int];
    final int? rotationIndex = message['rotation'] as int?;
    final int? maxDim = message['maxDim'] as int?;
    _checkScaledSize(width, height, width, height);

    int? rotateFlag() {
      if (rotationIndex == null) return null;
      return switch (CameraFrameRotation.values[rotationIndex]) {
        CameraFrameRotation.cw90 => cv.ROTATE_90_CLOCKWISE,
        CameraFrameRotation.cw180 => cv.ROTATE_180,
        CameraFrameRotation.cw270 => cv.ROTATE_90_COUNTERCLOCKWISE,
      };
    }

    cv.Mat shrink(cv.Mat m, int maxDim) {
      final double scale = maxDim / (m.cols > m.rows ? m.cols : m.rows);
      final int width = (m.cols * scale).toInt();
      final int height = (m.rows * scale).toInt();
      _checkScaledSize(m.cols, m.rows, width, height);
      return cv.resize(m, (width, height), interpolation: cv.INTER_LINEAR);
    }

    cv.Mat maybeResize(cv.Mat m) {
      if (maxDim == null || (m.cols <= maxDim && m.rows <= maxDim)) return m;
      final resized = shrink(m, maxDim);
      m.dispose();
      return resized;
    }

    cv.Mat maybeRotate(cv.Mat m) {
      final flag = rotateFlag();
      if (flag == null) return m;
      final rotated = cv.rotate(m, flag);
      m.dispose();
      return rotated;
    }

    switch (conversion) {
      case CameraFrameConversion.bgra2bgr:
      case CameraFrameConversion.rgba2bgr:
        final bgraOrRgba = _matFromBytes(
          height,
          strideCols,
          cv.MatType.CV_8UC4,
          bytes,
        );
        cv.Mat current = strideCols != width
            ? bgraOrRgba.region(cv.Rect(0, 0, width, height))
            : bgraOrRgba;

        if (maxDim != null &&
            (current.cols > maxDim || current.rows > maxDim)) {
          final resized = shrink(current, maxDim);
          if (!identical(current, bgraOrRgba)) current.dispose();
          current = resized;
        }

        final flag = rotateFlag();
        if (flag != null) {
          final rotated = cv.rotate(current, flag);
          if (!identical(current, bgraOrRgba)) current.dispose();
          current = rotated;
        }

        final cvtCode = conversion == CameraFrameConversion.bgra2bgr
            ? cv.COLOR_BGRA2BGR
            : cv.COLOR_RGBA2BGR;
        final bgr = cv.cvtColor(current, cvtCode);
        if (!identical(current, bgraOrRgba)) current.dispose();
        bgraOrRgba.dispose();
        return bgr;

      case CameraFrameConversion.yuv2bgrNv12:
      case CameraFrameConversion.yuv2bgrNv21:
      case CameraFrameConversion.yuv2bgrI420:
        final yuvMat = _matFromBytes(
          height + height ~/ 2,
          width,
          cv.MatType.CV_8UC1,
          bytes,
        );
        final cvtCode = switch (conversion) {
          CameraFrameConversion.yuv2bgrNv12 => cv.COLOR_YUV2BGR_NV12,
          CameraFrameConversion.yuv2bgrNv21 => cv.COLOR_YUV2BGR_NV21,
          CameraFrameConversion.yuv2bgrI420 => cv.COLOR_YUV2BGR_I420,
          _ => cv.COLOR_YUV2BGR_NV12,
        };
        cv.Mat current = cv.cvtColor(yuvMat, cvtCode);
        yuvMat.dispose();
        current = maybeResize(current);
        current = maybeRotate(current);
        return current;
    }
  }

  /// Extracts the fields [detectFromMatBytes] needs from [image].
  ///
  /// Mat.data ignores row stride, so a non-continuous Mat (e.g. an ROI view
  /// from region()) would ship scrambled pixels. Pack it into a continuous
  /// copy first. The returned bytes are copied out before the clone is
  /// disposed, so the caller owns plain data either way.
  ({Uint8List data, int width, int height, int matType}) _extractMatFields(
    cv.Mat image,
  ) {
    if (!image.isContinuous) {
      final cv.Mat packed = image.clone();
      try {
        final Uint8List view = packed.data;
        return (
          data: Uint8List(view.length)..setAll(0, view),
          width: packed.cols,
          height: packed.rows,
          matType: packed.type.value,
        );
      } finally {
        packed.dispose();
      }
    }
    return (
      data: image.data,
      width: image.cols,
      height: image.rows,
      matType: image.type.value,
    );
  }

  /// Detection isolate entry point.
  @pragma('vm:entry-point')
  static void _detectionIsolateEntry(_DetectionIsolateStartupData data) async {
    final SendPort mainSendPort = data.sendPort;
    final ReceivePort workerReceivePort = ReceivePort();

    _ObjectDetectorCore? core;

    try {
      final modelBytes = data.modelBytes.materialize().asUint8List();

      final model = ObjectDetectionModel.values.firstWhere(
        (m) => m.name == data.modelName,
      );
      final performanceMode = PerformanceMode.values.firstWhere(
        (m) => m.name == data.performanceModeName,
      );

      core = _ObjectDetectorCore();
      await core.initializeFromBuffers(
        modelBytes: modelBytes,
        model: model,
        performanceConfig: PerformanceConfig(
          mode: performanceMode,
          numThreads: data.numThreads,
        ),
        useCompiledModel: data.useCompiledModel,
        accelerators: data.acceleratorIndices
            .map((i) => Accelerator.values[i])
            .toSet(),
        precision: Precision.values[data.precisionIndex],
      );

      mainSendPort.send(workerReceivePort.sendPort);
    } catch (e, st) {
      mainSendPort.send({
        'error': 'Detection isolate initialization failed: $e\n$st',
      });
      return;
    }

    ObjectDetectorOptions parseOptions(Map message) =>
        ObjectDetectorOptions.fromMap(
          Map<String, dynamic>.from(message['options'] as Map),
        );

    Future<Object?> runDetect(
      _ObjectDetectorCore c,
      cv.Mat mat,
      ObjectDetectorOptions options,
    ) async {
      try {
        final dets = await c.detectDirect(mat, options);
        return dets.map((d) => d.toMap()).toList();
      } finally {
        mat.dispose();
      }
    }

    serveIsolateRpc(
      mainSendPort: mainSendPort,
      receivePort: workerReceivePort,
      handlers: {
        'detect': (message) {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'ObjectDetectorCore not initialized in isolate',
            );
          }
          final mat = _decodeImageBytes(_extractBytes(message));
          if (mat.isEmpty) {
            mat.dispose();
            throwDecodeFailure();
          }
          return runDetect(c, mat, parseOptions(message));
        },
        'detectMat': (message) {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'ObjectDetectorCore not initialized in isolate',
            );
          }
          return runDetect(
            c,
            _matFromMessage(message, _extractBytes(message)),
            parseOptions(message),
          );
        },
        'detectCameraFrame': (message) {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'ObjectDetectorCore not initialized in isolate',
            );
          }
          return runDetect(
            c,
            _matFromCameraFrameMessage(message, _extractBytes(message)),
            parseOptions(message),
          );
        },
      },
      onDispose: () async {
        core?.dispose();
        core = null;
      },
    );
  }
}

class _ObjectDetectorWorker extends IsolateWorkerBase {
  @override
  String get workerDisposeOp => 'dispose';

  Future<void> initialize({
    required Uint8List modelBytes,
    required ObjectDetectionModel model,
    required PerformanceConfig performanceConfig,
    required bool useCompiledModel,
    required Set<Accelerator> accelerators,
    required Precision precision,
  }) async {
    await initWorker(
      (sendPort) => Isolate.spawn(
        ObjectDetector._detectionIsolateEntry,
        _DetectionIsolateStartupData(
          sendPort: sendPort,
          modelBytes: TransferableTypedData.fromList([modelBytes]),
          modelName: model.name,
          performanceModeName: performanceConfig.mode.name,
          numThreads: performanceConfig.numThreads,
          useCompiledModel: useCompiledModel,
          acceleratorIndices: accelerators.map((a) => a.index).toList(),
          precisionIndex: precision.index,
        ),
        debugName: 'ObjectDetector.detection',
      ),
      timeout: const Duration(seconds: 30),
      timeoutMessage: 'Detection isolate initialization timed out',
    );
  }
}
