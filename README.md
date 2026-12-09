<h1 align="center">object_detection</h1>

<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/object_detection"><img src="https://img.shields.io/pub/v/object_detection?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/object_detection/score"><img src="https://img.shields.io/pub/points/object_detection?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/object_detection/actions/workflows/build.yml"><img src="https://github.com/hugocornellier/object_detection/actions/workflows/build.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/hugocornellier/object_detection/actions/workflows/integration.yml"><img src="https://github.com/hugocornellier/object_detection/actions/workflows/integration.yml/badge.svg" alt="Tests"></a>
<a href="https://github.com/hugocornellier/object_detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

<p align="center">
  <img src="assets/screenshots/object-detection-demo.webp" alt="Real-time on-device object detection (COCO) running on iPhone, built with object_detection and flutter_litert" width="640">
</p>

Flutter implementation of Google's [MediaPipe Object Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) using LiteRT (formerly TensorFlow Lite). Detects 80 COCO object classes (person, car, cat, dog, ...) with bounding boxes and confidence scores. Completely local: no remote API, just pure on-device, offline detection.

## Features

- On-device object detection across 80 COCO classes, runs fully offline
- Bounding boxes + class labels + confidence scores
- Two model variants tradeable for accuracy vs. speed (EfficientDet-Lite0, EfficientDet-Lite2)
- Per-call options: score threshold, max results, category allow / deny lists
- Truly cross-platform: compatible with Android, iOS, macOS, Windows, and Linux
- Background isolate: the UI thread is never blocked during inference
- Live camera support: YUV/BGRA conversion + rotation + downscale all run off the UI thread

## Quick Start

The package ships no model files. From your app's root folder, bundle the
models your code uses (see [Getting the models](#getting-the-models) for the
other ways):

```bash
dart run object_detection:download_models
```

```dart
import 'package:object_detection/object_detection.dart';

Future main() async {
  // Initialize detector, run inference on image
  ObjectDetector detector = await ObjectDetector.create();
  List<DetectedObject> detections = await detector.detect(imageBytes);

  // Iterate through detected objects
  for (final obj in detections) {
    print('${obj.categoryName} (${(obj.score * 100).toStringAsFixed(1)}%) '
          'at (${obj.boundingBox.topLeft.x.toInt()}, '
          '${obj.boundingBox.topLeft.y.toInt()})');
  }

  await detector.dispose();
}
```

Already have bytes (from a file or the network)? Use `detect(imageBytes)`. For live camera streams, use `detectFromCameraImage(...)` (keeps all OpenCV work off the UI thread, see below). For a pre-decoded `cv.Mat`, use `detectFromMat(mat)`.

## Getting the models

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in.

| File | Size | Needed for | Licence |
|------|------|------------|---------|
| `efficientdet_lite0.tflite` | 13.8 MB | `ObjectDetectionModel.efficientDetLite0` (the default) | Apache 2.0 (trained on COCO) |
| `efficientdet_lite2.tflite` | 23.1 MB | `ObjectDetectionModel.efficientDetLite2` | Apache 2.0 (trained on COCO) |

`initialize()` loads only the file for the model you pick.
`ObjectDetector.modelFilesFor(model: ...)` returns it, and
`dart run object_detection:download_models --list` prints the table with
SHA-256 sums. The 90 class names (`labelmap.txt` in 1.x) are compiled into the
package as `kObjectDetectionLabels`, so there is no label file to fetch.

The files come from the
[`models-v1` release](https://github.com/hugocornellier/object_detection/releases/tag/models-v1),
with both also on
[Hugging Face](https://huggingface.co/hugocornellier/object_detection-models)
as a backup host. Every file is checked against its SHA-256, whichever host
served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run object_detection:download_models
```

The command scans your `lib/` for the object_detection API you use
(`ObjectDetector`, `ObjectDetection`, `ObjectDetectionModel.efficientDetLite2`,
...), prints what it found and why, downloads only those files into
`assets/object_detection/models/` and adds that folder to your `pubspec.yaml`
assets (`--no-pubspec` to skip). When a choice is not a constant (for example
`model: userChoice`), it bundles every model that choice could need. The same
happens for `ObjectDetector()` followed by `initialize(model: ...)` and for
`ObjectDetection.create(model)`, whose model the scanner does not tie to the
call: pass `--models` (B) there to bundle only one. Then:

```dart
final detector = await ObjectDetector.create(); // = models: ObjectModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
dart run object_detection:download_models --models efficientdet_lite0.tflite
# or every file:
dart run object_detection:download_models --all
```

The runtime code is the same as A. Asking for a model that was not bundled
throws an `ObjectModelException` with reason `notBundled`, whose message gives
the exact command and `pubspec.yaml` line that add it.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's support folder (browser storage
on the web):

```dart
const model = ObjectDetectionModel.efficientDetLite2;
final models = ObjectModels.download();
final files = ObjectDetector.modelFilesFor(model: model);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = await ObjectDetector.create(model: model, models: models);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Each host gets 3 attempts (backoff 1 s, 2 s, 4 s) for network errors,
timeouts, HTTP 408, 429 and 5xx and wrong bytes; a 403 or 404 moves to the
next host at once. `hosts:` replaces the default hosts; spread
`ObjectModels.defaultHosts` to keep them as fallbacks:

```dart
ObjectModels.download(
  hosts: ['https://models.example.com/object', ...ObjectModels.defaultHosts],
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
);
```

A host is a base URL; the file name is appended to it. Your own host can serve
any subset of the files: the SHA-256 check makes every host safe.

**D. Some bundled, some downloaded, the rest excluded**

Bundle Lite0 (`--models efficientdet_lite0.tflite`), download Lite2 only if
the user picks it, and never fetch anything else:

```dart
final models = ObjectModels.bundledThenDownload(
  allowedModels: {'efficientdet_lite2.tflite'},
);
final detector = await ObjectDetector.create(
  model: ObjectDetectionModel.efficientDetLite2,
  models: models,
);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = ObjectModels.custom((file) => myStorage.read(file));
final detector = await ObjectDetector.create(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...).
`ObjectDetection.create(model, models: ...)` takes the same `models` argument.

### Network notes for runtime downloads (C and D)

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** hosts must send CORS headers. The web default hosts
  (`raw.githubusercontent.com` and Hugging Face) do; GitHub release downloads
  do not. (The detector itself uses OpenCV through FFI and does not run on the
  web; the model loading API does.)

Without network access the download fails with an `ObjectModelException`
whose first line sums up every attempt (for example `GitHub 3x offline;
Hugging Face 3x offline`) and then says what to fix. Bundle the models (A or
B) for apps that must work offline.

### Errors

| Exception | When |
|-----------|------|
| `StateError` | `detect()` called before `initialize()`, or `initialize()` called twice |
| `ObjectModelException` | A model file cannot be loaded. `reason` is a `ModelErrorReason` (`notBundled`, `notAllowed`, `offline`, `timeout`, `notFound`, `httpError`, `checksumMismatch`, `cacheWriteFailed`); `attempts` lists every host tried; `message` names the file and what to do |

## Models

All TFLite models are sourced from Google's [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) framework. Google publishes no standalone model card for the EfficientDet-Lite object detectors; the architecture is described in the [EfficientDet paper](https://arxiv.org/abs/1911.09070):

| Model | File | Input | Best For | Paper |
|-------|------|-------|----------|-------|
| EfficientDet-Lite0 (default) | `efficientdet_lite0.tflite` | 320×320 | Balanced speed/accuracy | [arXiv 1911.09070](https://arxiv.org/abs/1911.09070) |
| EfficientDet-Lite2 | `efficientdet_lite2.tflite` | 448×448 | Higher accuracy, slower | [arXiv 1911.09070](https://arxiv.org/abs/1911.09070) |

`efficientdet_lite0.tflite` (13,836,895 bytes, SHA-256 `40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58`) and `efficientdet_lite2.tflite` (23,096,891 bytes, SHA-256 `ad2abbf2b4e10585e15176fd7b5ef03c28dda959ae26fc142549fdd1814db91d`) are byte-identical to Google's official MediaPipe float32 v1 builds ([lite0](https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite) · [lite2](https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite)). Both models are Apache 2.0 licensed; see [Model sources and licences](#model-sources-and-licences).

Both models output detections over 80 COCO classes (90 entries in the label
map, `kObjectDetectionLabels`; some are placeholder `???` slots to keep
alignment with the original COCO category IDs). Trained on COCO (annotations
CC BY 4.0); see [Model sources and licences](#model-sources-and-licences).

## Model sources and licences

The Dart code in this package is Apache 2.0 (see [`LICENSE`](LICENSE)). Both models are Google MediaPipe builds of EfficientDet-Lite, also under Apache 2.0, and may be used commercially under its conditions. They were trained on COCO, which has its own terms (see below).

| File | What it does | Original source (exact version) | Maker | Code licence | Weights licence | Training data and its terms | Commercial use | Our modifications | SHA-256 (first 16) |
|---|---|---|---|---|---|---|---|---|---|
| `efficientdet_lite0.tflite` | Object detector, 320x320 (default) | https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite (float32, version 1) | Google LLC (MediaPipe; EfficientDet from [google/automl](https://github.com/google/automl)) | Apache-2.0 | Apache-2.0 (MediaPipe repository licence; Google publishes no model card for these) | COCO, 80 classes ([terms](https://cocodataset.org/#termsofuse): annotations CC BY 4.0, images under their own Flickr licences) | Yes (Apache-2.0 conditions) | None | `40338edf5ec70d43` |
| `efficientdet_lite2.tflite` | Object detector, 448x448 | https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite (float32, version 1) | Google LLC (as above) | Apache-2.0 | Apache-2.0 (as above) | COCO, as above | Yes (Apache-2.0 conditions) | None | `ad2abbf2b4e10585` |
| Class names (`kObjectDetectionLabels`; `labelmap.txt` in the release) | COCO class names, 90 entries (10 are `???` placeholders that keep the original COCO category IDs) | The `labels.txt` file embedded in Google's `efficientdet_lite0.tflite` above | Google LLC (MediaPipe) | Apache-2.0 | n/a (not a model) | COCO category names | Yes (Apache-2.0 conditions) | Extracted and renamed (bytes unchanged); compiled into the package as a Dart constant | `f8803ef7900160c6` |

Architecture: Mingxing Tan, Ruoming Pang, Quoc V. Le, "EfficientDet: Scalable and Efficient Object Detection", CVPR 2020, [arXiv 1911.09070](https://arxiv.org/abs/1911.09070).

### What your app must do

- Give your users a copy of the Apache License 2.0 and keep the attribution to Google LLC / MediaPipe. This package's [`NOTICE`](NOTICE) does both, and the package adds it to Flutter's licence page (`showLicensePage`, under "object_detection models") the first time it loads a model. Flutter collects each package's `LICENSE` file but not a file named `NOTICE`, so an app with its own licences screen should show the `NOTICE` there too.
- **COCO:** the models were trained on COCO. The COCO annotations are licensed under CC BY 4.0 and the images remain under their own Flickr licences. This package ships no COCO images; crediting COCO, as the `NOTICE` does, is good practice.
- If you modify a model file and redistribute it, Apache-2.0 section 4(b) requires a prominent notice that you changed it.

### Where the files are hosted

This package ships no model files on pub.dev. Each file is published unchanged as an asset of the [`models-v1` GitHub release](https://github.com/hugocornellier/object_detection/releases/tag/models-v1). The two `.tflite` files are also mirrored on Hugging Face at [hugocornellier/object_detection-models](https://huggingface.co/hugocornellier/object_detection-models), pinned to commit `a084a89865ea8a349ac8194533958362344b3f1d`. The class names are compiled into the package, so `labelmap.txt` is never downloaded. Whichever host a file comes from, the downloader and `dart run object_detection:download_models` check it against the SHA-256 in this package's built-in table.

### Only the models you use

An app gets only the models its code uses. `dart run object_detection:download_models` with no flags (`--auto`) scans your app's `lib/` code and bundles only those files; `--models a,b` and `--all` choose explicitly. At runtime, `initialize()` loads only the model you configured (Lite0 or Lite2).

## Bounding Boxes

The `boundingBox` property returns a `BoundingBox` representing the object bounding box in absolute pixel coordinates. The `BoundingBox` provides convenient access to corner points, dimensions, and center.

### Accessing Corners

```dart
final BoundingBox boundingBox = obj.boundingBox;

// Access individual corners by name (each is a Point with x and y)
final Point topLeft     = boundingBox.topLeft;
final Point topRight    = boundingBox.topRight;
final Point bottomRight = boundingBox.bottomRight;
final Point bottomLeft  = boundingBox.bottomLeft;

print('Top-left: (${topLeft.x}, ${topLeft.y})');
```

### Additional Bounding Box Parameters

```dart
final BoundingBox boundingBox = obj.boundingBox;

final double width  = boundingBox.width;
final double height = boundingBox.height;
final Point center  = boundingBox.center;

print('Size: ${width} x ${height}');
print('Center: (${center.x}, ${center.y})');

// All corners as a list (order: top-left, top-right, bottom-right, bottom-left)
final List<Point> allCorners = boundingBox.corners;
```

## Categories

Each detection carries one or more `Category` objects with the predicted class
index, score, and label string. For object detection the model emits one top
class per box, so `obj.category` gives the dominant class:

```dart
final cat = obj.category;
print('${cat.categoryName} (index ${cat.index}, score ${cat.score})');
```

## Per-call Options

`detect(...)` accepts an optional `ObjectDetectorOptions` for filtering:

```dart
// Threshold + cap
final results = await detector.detect(
  imageBytes,
  options: const ObjectDetectorOptions(
    scoreThreshold: 0.5,
    maxResults: 5,
  ),
);

// Only people and cars
final filtered = await detector.detect(
  imageBytes,
  options: const ObjectDetectorOptions(
    scoreThreshold: 0.4,
    categoryAllowlist: ['person', 'car'],
  ),
);

// Or exclude certain classes
final hideTraffic = await detector.detect(
  imageBytes,
  options: const ObjectDetectorOptions(
    categoryDenylist: ['traffic light', 'stop sign'],
  ),
);
```

`categoryAllowlist` and `categoryDenylist` are mutually exclusive. Pass at
most one.

## Live Camera Detection

For real-time object detection from a camera feed, use `detectFromCameraImage`. All processing runs off the UI thread.

> **Desktop (Windows / macOS / Linux):** The default `camera` package does not include a streaming implementation for desktop platforms. You must also add [`camera_desktop`](https://pub.dev/packages/camera_desktop) to your `pubspec.yaml`, otherwise `startImageStream` throws `UnimplementedError: onStreamedFrameAvailable() is not implemented`.
> ```yaml
> dependencies:
>   camera: ^0.12.0
>   camera_desktop: ^2.0.0   # required for Windows, macOS, and Linux streaming
> ```
>
> The frame's byte order (BGRA or RGBA) is read from `CameraImage.format.raw`, so camera_desktop 1.x and 2.x both work without an `isBgra` argument.

```dart
import 'package:camera/camera.dart';
import 'package:object_detection/object_detection.dart';

final detector = await ObjectDetector.create();

final cameras = await availableCameras();
final camera = CameraController(
  cameras.first,
  ResolutionPreset.medium,
  enableAudio: false,
  imageFormatGroup: ImageFormatGroup.yuv420, // prevents JPEG fallback on Android; ignored on desktop
);
await camera.initialize();

camera.startImageStream((CameraImage image) async {
  final detections = await detector.detectFromCameraImage(
    image,
    // rotation: rotationForFrame(...), // recommended on Android/iOS
    options: const ObjectDetectorOptions(scoreThreshold: 0.5, maxResults: 10),
    maxDim: 640,
  );
  // Process detections...
});
```

Tips:
- Pass `rotation:` on Android/iOS so the detector sees upright frames. Use `rotationForFrame(...)` to compute the correct value from sensor orientation and device orientation. On desktop frames are always upright so omit it.
- Pass `maxDim: 640` to downscale frames before inference. Recommended: full-res frames waste bandwidth since the model input is much smaller.
- Mirror the overlay on the front camera to match `CameraPreview`'s auto-mirrored texture.
- For advanced use, `prepareCameraFrame(...)` + `detectFromCameraFrame(...)` is the lower-level two-step API.


### Production pipeline

The snippet above is the minimum. A real live-camera screen also needs to drop
frames it cannot keep up with, track orientation as the device rotates, and map
results onto a preview that is cropped and possibly mirrored. `flutter_litert`
ships all of that, and this package's example app wires it together:

```dart
import 'package:flutter_litert/flutter_litert.dart';

final _throttle = FrameThrottle();   // drop frames while one is in flight
final _fps = FpsCounter();

void _onFrame(CameraImage image) {
  _throttle.run(() async {
    final rotation = rotationForFrame(
      width: image.width,
      height: image.height,
      sensorOrientation: camera.sensorOrientation,
      isFrontCamera: camera.lensDirection == CameraLensDirection.front,
      deviceOrientation: controller.value.deviceOrientation,
    );

    // The coordinate space results come back in. Map the overlay against
    // THIS, not the raw CameraImage size.
    final size = detectionSize(
      width: image.width, height: image.height,
      rotation: rotation, maxDim: 640,
    );

    final objects = await detector.detectFromCameraImage(
      image,
      rotation: rotation,
    options: ObjectDetectorOptions.defaults,
      maxDim: 640,
    );

    if (_fps.tick() && mounted) setState(() => fps = _fps.fps);
    if (mounted) setState(() { this.objects = objects; imageSize = size; });
  });
}
```

And in the overlay painter, one transform handles cover-fit cropping and
front-camera mirroring:

```dart
final t = CoverFitTransform.cover(
  sourceWidth: imageSize.width,
  sourceHeight: imageSize.height,
  viewWidth: size.width,
  viewHeight: size.height,
  mirror: isFrontCamera,
);
canvas.drawCircle(t.map(p.x, p.y), t.scaleLength(3), paint);
```

Without `FrameThrottle`, inference queues behind the stream and the overlay
drifts steadily further behind reality while the frame rate still looks healthy.

### The example app is the reference implementation

The [example app](https://pub.dev/packages/object_detection/example) ships a complete, working live-camera screen
and is the best place to see these pieces used together in real code:

- frame throttling and FPS reporting
- orientation handling across all four device orientations
- front/back camera switching with correct mirroring
- cover-fit overlay mapping via `CoverFitTransform`
- running inference off the UI thread in a detection isolate

`face_detection_tflite`, `pose_detection`, `hand_detection`, and
`object_detection` all follow the same structure, so the pattern transfers
directly between them. See the
[Live camera](https://pub.dev/packages/flutter_litert#live-camera) section of
`flutter_litert` for the underlying helpers.

## Background Processing

All inference runs automatically in a background isolate: the UI thread is never blocked during anchor decoding, NMS, or label resolution. No special configuration is needed; `ObjectDetector` handles isolate management internally. The model bytes are loaded on the calling isolate (through `models`) and sent to the worker isolate as `TransferableTypedData`.

## Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.1` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0 or newer, add the block
  below to your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `object_detection` cannot set it for you.

## Performance

### Inference engines

The package can run inference on either of two LiteRT engines.

| | `Interpreter` (default) | `CompiledModel` (LiteRT Next) |
|---|---|---|
| Enable with | nothing, it is the default | `useCompiledModel: true` |
| Configured by | `performanceConfig` | `accelerators`, `precision` |
| Hardware | platform delegate (see below) | GPU, with automatic CPU fallback |
| Status | GPU/Metal/CoreML delegates are deprecated in `flutter_litert`, slated for removal in 4.0.0 | the forward-looking API |

```dart
// LiteRT Next, GPU with automatic CPU fallback.
final detector = await ObjectDetector.create(useCompiledModel: true);

// LiteRT Next, pinned to CPU.
final detector = await ObjectDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);
```

`CompiledModel` is substantially faster wherever a usable GPU exists. Measured
end-to-end through `ObjectDetector.detect()` on macOS (Apple Silicon, debug
build), same process, same images:

| Model | `Interpreter` | `CompiledModel` | Speedup |
|-------|--------------|-----------------|---------|
| Lite0 | 10.7-11.9 ms | 5.0-8.8 ms | 1.3-2.1x |
| Lite2 | 29.4-30.4 ms | 8.9-10.9 ms | 2.8-3.3x |

The two engines agree on what they detect. GPU fp16 arithmetic shifts scores by
roughly 1e-3, which is occasionally enough to swap the rank of two detections
whose scores are tied to three decimals.

The package default is deliberately left on the `Interpreter` path, matching
the other LiteRT demo packages, so adding `object_detection` to an app never
silently changes its inference engine. Opt in per detector once you have
measured it on your target hardware.

The **example app** does default to `CompiledModel`, and every screen carries a
`CM` / `Interpreter` badge that switches engines live so you can compare them against
the reported inference time. If `CompiledModel` cannot be created on the
device, the example falls back to the `Interpreter` engine and the badge
reports what is actually running.

### Hardware Acceleration

On the `Interpreter` path the package automatically selects the best
acceleration strategy for each platform:

| Platform | Default Delegate | Speedup | Notes |
|----------|-----------------|---------|-------|
| **macOS** | XNNPACK | 2-5x | SIMD vectorization (NEON on ARM, AVX on x86) |
| **Linux** | XNNPACK | 2-5x | SIMD vectorization |
| **iOS** | Metal GPU | 2-4x | Hardware GPU acceleration |
| **Android** | XNNPACK | 2-5x | ARM NEON SIMD acceleration |
| **Windows** | XNNPACK | 2-5x | SIMD vectorization (AVX on x86) |

No configuration needed: just call `ObjectDetector.create()` (or `initialize()`) and you get the optimal performance for your platform.

### Measured latency

Median per-image latency on `cat.jpg` (640×480) with EfficientDet-Lite0 after warm-up:

| Platform | Median |
|----------|--------|
| macOS host (Apple Silicon) | ~31 ms |
| iPhone 16 Pro simulator | ~40 ms |
| Android emulator (Pixel 8, API 36) | ~41 ms |

### Reproducing these numbers

The example app ships the benchmark suite used for every figure above:

```bash
cd example
flutter test integration_test/object_detector_benchmark_test.dart -d macos  # e2e + per-stage
flutter test integration_test/stage_attribution_test.dart -d macos          # invoke vs decode vs NMS
flutter test integration_test/engine_sweep_test.dart -d macos               # every delegate and engine
flutter test integration_test/compiledmodel_ab_test.dart -d macos           # engine A/B + agreement
```

Each case prints a `BENCH_JSON` line for machine diffing alongside the
human-readable summary.

### Advanced Performance Configuration

The `performanceConfig` parameter works on both `create()` and `initialize()`.

```dart
// Auto mode (default): optimal for each platform
final detector = await ObjectDetector.create();
// Equivalent to:
final detector = await ObjectDetector.create(
  performanceConfig: PerformanceConfig.auto(),
);

// Force XNNPACK (all native platforms)
final detector = await ObjectDetector.create(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);

// Force the GPU delegate (Metal on iOS and macOS; XNNPACK on Android since flutter_litert 4.0.0)
final detector = await ObjectDetector.create(
  performanceConfig: PerformanceConfig.gpu(),
);

// CPU-only (maximum compatibility)
final detector = await ObjectDetector.create(
  performanceConfig: PerformanceConfig.disabled,
);
```

### Advanced: Direct Mat Input

For live camera streams, you can bypass image encoding/decoding entirely by passing a `Mat` directly to `detectFromMat()`:

```dart
import 'package:object_detection/object_detection.dart';

Future<void> processFrame(Mat frame) async {
  final detector = await ObjectDetector.create();

  // Direct Mat input: fastest for video streams
  final detections = await detector.detectFromMat(frame);

  frame.dispose(); // always dispose Mats after use
  await detector.dispose();
}
```

**When to use `Mat` input:**
- You already have a decoded `cv.Mat` from another OpenCV pipeline
- You need to preprocess images with OpenCV before detection

For live camera streams, prefer `detectFromCameraImage(...)`: it keeps all `cvtColor` / `rotate` / downscale work inside the detection isolate rather than on the UI thread.

**For all other cases**, pass image bytes (`Uint8List`) to `detect()`.

### Advanced: Raw Pixel Bytes Input

If you already have raw pixel data as a `Uint8List` (e.g. from an isolate worker or image processing pipeline), use `detectFromMatBytes()` to skip constructing a `cv.Mat` on the calling thread entirely:

```dart
final Uint8List rawPixels = ...;
final int width = 1920;
final int height = 1080;

final detections = await detector.detectFromMatBytes(
  rawPixels,
  width: width,
  height: height,
  // matType: 16 (CV_8UC3/BGR) is the default
);
```

This is the fastest path when you already have raw pixel bytes: the data is transferred to the background isolate via zero-copy `TransferableTypedData`, and the `cv.Mat` is reconstructed there instead of on the calling thread.

### Memory Considerations

`ObjectDetector` holds the TFLite model (~14 MB for EfficientDet-Lite0, ~24 MB for Lite2) in a background isolate. Always call `dispose()` when finished to release these resources. Image data is transferred using zero-copy `TransferableTypedData`, minimizing memory overhead.

## Example

The [sample code](https://pub.dev/packages/object_detection/example) from the pub.dev example tab includes a Flutter app demonstrating:

- Bounding boxes with class labels and confidence scores
- Compare `efficientDetLite0` and `efficientDetLite2` models side-by-side
- Adjustable score threshold and max-results sliders
- Real-time inference timing display

## Inspiration

This package is built on top of Google's [MediaPipe Object Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) models and structurally mirrors the sister plugin **[face_detection_tflite](https://pub.dev/packages/face_detection_tflite)**, sharing the same isolate-based architecture, performance configuration, camera frame handling, and OpenCV/LiteRT pipeline.
