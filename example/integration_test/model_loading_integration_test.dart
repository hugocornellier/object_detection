// Model loading on a device: every ObjectModels mode, every error reason
// an app can meet, host fallback, and detection equivalence across modes.
//
// The example app must first bundle its models with
// `dart run object_detection:download_models` (no flags: --auto, which
// scans lib/ and finds every file the app uses) and list the folder
// `assets/object_detection/models/` under `flutter: assets:`. CI does both.
//
//   flutter test integration_test/model_loading_integration_test.dart -d macos
//
// The web side of the same checks (the example app is FFI-only) lives in
// test_harness/model_loading_web.

// sha256Hex is the package's own SHA-256, not part of its public API.
// ignore_for_file: implementation_imports

import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_litert/model_loading.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:object_detection/object_detection.dart';
import 'package:path_provider/path_provider.dart';

/// The model file the standard detection loads (the default model).
const String testFile = 'efficientdet_lite0.tflite';

/// The other model file, which the standard detection does not load.
const String otherFile = 'efficientdet_lite2.tflite';

/// The models the standard detection loads; mode B bundles exactly these.
final Set<String> detectionModels = ObjectDetector.modelFilesFor().toSet();

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/object_detection/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of this package.
final String huggingFaceHost = ObjectModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

const String _sampleImage = 'assets/samples/cat.jpg';
const Duration _noHang = Duration(minutes: 3);

/// Runs the standard detection (the default EfficientDet-Lite0 model on
/// `cat.jpg`, on the CPU, score threshold 0.3 as the integration test uses)
/// with [models] (null: the default, [ObjectModels.bundled]).
Future<List<DetectedObject>> runDetection(ObjectModels? models) async {
  final detector = ObjectDetector();
  await detector.initialize(
    performanceConfig: PerformanceConfig.disabled,
    models: models,
  );
  try {
    final data = await rootBundle.load(_sampleImage);
    return await detector.detect(
      data.buffer.asUint8List(),
      options: const ObjectDetectorOptions(scoreThreshold: 0.3),
    );
  } finally {
    await detector.dispose();
  }
}

/// Fails unless [actual] and [expected] are the same detection result.
///
/// The same model bytes on the same backend give the same result, so the
/// tolerances only absorb float rounding: 0.5 px for boxes, 1e-3 for scores.
void expectEquivalent(
  List<DetectedObject> actual,
  List<DetectedObject>? expected,
  String mode,
) {
  expect(expected, isNotNull, reason: '$mode: no mode A result');
  final e = expected!;
  expect(actual.length, e.length, reason: '$mode: detection count');
  for (var i = 0; i < actual.length; i++) {
    final why = '$mode: object $i';
    final a = actual[i];
    expect(a.categoryName, e[i].categoryName, reason: '$why category');
    expect(a.score, closeTo(e[i].score, 1e-3), reason: '$why score');
    final ab = a.boundingBox;
    final eb = e[i].boundingBox;
    expect(ab.topLeft.x, closeTo(eb.topLeft.x, 0.5), reason: '$why left');
    expect(ab.topLeft.y, closeTo(eb.topLeft.y, 0.5), reason: '$why top');
    expect(ab.width, closeTo(eb.width, 0.5), reason: '$why width');
    expect(ab.height, closeTo(eb.height, 0.5), reason: '$why height');
  }
}

/// The expectations object_detection_integration_test.dart holds for
/// `cat.jpg`: at least one object, a cat among them, sane boxes.
void expectBaseline(List<DetectedObject> objects) {
  expect(objects, isNotEmpty, reason: 'cat.jpg: at least one object');
  expect(
    objects.any((d) => d.categoryName == 'cat'),
    isTrue,
    reason: 'cat.jpg: a "cat" detection',
  );
  for (final d in objects) {
    expect(d.score, inInclusiveRange(0.3, 1.0));
    expect(d.boundingBox.width, greaterThan(0));
    expect(d.boundingBox.height, greaterThan(0));
  }
}

/// Fails unless [bytes] are exactly the published [name].
void expectVerified(String name, Uint8List bytes) {
  final entry = ObjectModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256Hex(bytes), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  List<DetectedObject>? bundledResult;

  Future<void> clearDownloads() => ObjectModels.download().clearCache();

  group('A: models bundled by download_models --auto', () {
    test('every file the app uses is bundled and verified', () async {
      final models = ObjectModels.bundled();
      final names = ObjectModels.files.map((f) => f.name).toList();
      // The example offers both models, so --auto bundles both.
      expect(await models.missing(names), isEmpty);
      for (final name in names) {
        expectVerified(name, await models.load(name).timeout(_noHang));
      }
    });

    test('detection works with the bundled models', () async {
      bundledResult = await runDetection(
        ObjectModels.bundled(),
      ).timeout(_noHang);
      expectBaseline(bundledResult!);
    });

    test('the default (no models argument) is the bundled mode', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });

    test('ObjectDetection.create loads through the provider too', () async {
      final requested = <String>[];
      final bundled = ObjectModels.bundled();
      final od = await ObjectDetection.create(
        ObjectDetectionModel.efficientDetLite2,
        performanceConfig: PerformanceConfig.disabled,
        models: ObjectModels.custom((name) {
          requested.add(name);
          return bundled.load(name);
        }),
      ).timeout(_noHang);
      try {
        expect(od.inputWidth, kEfficientDetLite2Size);
      } finally {
        od.dispose();
      }
      expect(requested, [otherFile]);
    });
  });

  group('B: only the chosen models bundled (--models)', () {
    test('detection works with only its own model bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        ObjectModels.bundled(bundle: bundle),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served.toSet(), detectionModels);
    });

    test('an unbundled model fails with notBundled and the fix', () async {
      final models = ObjectModels.bundled(
        bundle: _SubsetBundle(detectionModels),
      );
      expect(await models.missing([otherFile, testFile]), [otherFile]);
      final error = await _failure(models.load(otherFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, otherFile);
      expect(
        error.message,
        contains('dart run object_detection:download_models --models '),
      );
      expect(error.message, contains('- assets/object_detection/models/'));
    });

    test('the real asset bundle reports a missing folder clearly', () async {
      final models = ObjectModels.bundled(
        directory: 'assets/object_detection/not_bundled',
      );
      expect(await models.isAvailable(testFile), isFalse);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/object_detection/not_bundled'),
      );
    });
  });

  group('C: models downloaded at runtime', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final fetcher = _CountingFetcher();
      final models = ObjectModels.download(fetcher: fetcher);
      final names = [testFile, otherFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      // The body is streamed: progress moves while each file arrives.
      for (final name in names) {
        final partial = events.where(
          (e) => e.file == name && e.fileBytes < e.fileTotal,
        );
        expect(partial.length, greaterThan(1), reason: '$name progress');
      }
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
          reason: 'progress never goes back',
        );
      }
      expect(events.map((e) => e.file).toSet(), names.toSet());
      expect(await models.missing(names), isEmpty);
      final folder = (await models.debugCacheDirectory(testFile))!;
      for (final name in names) {
        expect(
          File('$folder${Platform.pathSeparator}$name').lengthSync(),
          ObjectModels.files.firstWhere((f) => f.name == name).sizeBytes,
          reason: '$name stored in the default folder',
        );
      }
      final requests = fetcher.requests;
      expect(requests, 2);

      // Served from the cache: a fetcher that throws is never used.
      final offline = ObjectModels.download(fetcher: _ThrowingFetcher());
      expectVerified(testFile, await offline.load(testFile));
      expectVerified(otherFile, await offline.load(otherFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(fetcher.requests, requests);

      await models.remove(testFile);
      expect(await models.isAvailable(testFile), isFalse);
      expect(await models.isAvailable(otherFile), isTrue);
      // clearCache removes the package's model files and partial downloads
      // of them, and nothing else in the folder.
      final foreign = File('$folder${Platform.pathSeparator}app_file.txt')
        ..writeAsStringSync('kept');
      final part = File(
        '$folder${Platform.pathSeparator}$testFile.4242.9f3a.part',
      )..writeAsBytesSync([0]);
      await models.clearCache();
      expect(await models.isAvailable(otherFile), isFalse);
      expect(
        File('$folder${Platform.pathSeparator}$otherFile').existsSync(),
        isFalse,
      );
      expect(part.existsSync(), isFalse, reason: 'partial download removed');
      expect(foreign.readAsStringSync(), 'kept', reason: 'other file kept');
      foreign.deleteSync();
    });

    test('clearCache keeps the app files of a cacheDirectory folder', () async {
      // An app folder passed as is, with the app's own files in it.
      final appFolder = await Directory.systemTemp.createTemp('app_folder_');
      addTearDown(() => appFolder.delete(recursive: true));
      String inFolder(String name) =>
          '${appFolder.path}${Platform.pathSeparator}$name';
      File(inFolder('notes.txt')).writeAsStringSync('the app own file');
      Directory(inFolder('photos')).createSync();
      File(
        '${inFolder('photos')}${Platform.pathSeparator}$testFile',
      ).writeAsBytesSync([7]);

      final fetcher = _CountingFetcher();
      final models = ObjectModels.download(
        cacheDirectory: appFolder.path,
        fetcher: fetcher,
      );
      await models.download([testFile]).timeout(_noHang);
      expect(File(inFolder(testFile)).existsSync(), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(testFile), isFalse);
      expect(File(inFolder(testFile)).existsSync(), isFalse);
      expect(
        File(inFolder('notes.txt')).readAsStringSync(),
        'the app own file',
      );
      expect(
        File(
          '${inFolder('photos')}${Platform.pathSeparator}$testFile',
        ).readAsBytesSync(),
        [7],
      );
      // Downloads work again after clearCache.
      expectVerified(testFile, await models.load(testFile).timeout(_noHang));
      expect(fetcher.requests, 2);
    });

    test('concurrent loads of one file share one download', () async {
      final fetcher = _CountingFetcher();
      final models = ObjectModels.download(fetcher: fetcher);
      final results = await Future.wait([
        models.load(testFile),
        models.load(testFile),
        models.load(testFile),
      ]).timeout(_noHang);
      expect(fetcher.requests, 1);
      for (final bytes in results) {
        expectVerified(testFile, bytes);
      }
    });

    test('detection works with downloads into a fresh cache', () async {
      final fetcher = _CountingFetcher();
      final result = await runDetection(
        ObjectModels.download(fetcher: fetcher),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
      // Lazy: only the file the default model needs is downloaded.
      expect(fetcher.urls.map((u) => u.pathSegments.last), [testFile]);
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final fetcher = _CountingFetcher();
      final models = ObjectModels.bundledThenDownload(
        bundle: _SubsetBundle({testFile}),
        allowedModels: {otherFile},
        fetcher: fetcher,
      );

      expectVerified(testFile, await models.load(testFile));
      expect(fetcher.requests, 0, reason: 'bundled: no download');

      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(fetcher.requests, 1, reason: 'downloaded');

      // Nothing bundled and nothing allowed: the file is excluded.
      final excluded = ObjectModels.bundledThenDownload(
        bundle: _SubsetBundle(const {}),
        allowedModels: {otherFile},
        fetcher: fetcher,
      );
      final error = await _failure(excluded.load(testFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, testFile);
      expect(error.message, contains('excluded'));
      expect(fetcher.requests, 1, reason: 'excluded: no network');

      // The detector needs the excluded model, so it fails the same way.
      final detection = await _failure(runDetection(excluded));
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(fetcher.requests, 1, reason: 'excluded: still no network');
    });
  });

  group('custom loader', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final bundled = ObjectModels.bundled();
      final models = ObjectModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final result = await runDetection(models).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), detectionModels);
    });

    test('a failing custom loader surfaces its own error', () async {
      final models = ObjectModels.custom(
        (name) => Future.error(StateError('custom loader failed for $name')),
      );
      await expectLater(
        runDetection(models).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('app folder', () {
    test('the default cache folder of this platform', () async {
      final sep = Platform.pathSeparator;
      final tail = '${sep}object_detection${sep}models-v1';
      final support = (await getApplicationSupportDirectory()).path;
      // Printed first, so a failing folder lookup still shows the inputs.
      // ignore: avoid_print
      print(
        'APP FOLDER ${Platform.operatingSystem} inputs: '
        'path_provider=$support systemTemp=${Directory.systemTemp.path} '
        'exe=${Platform.resolvedExecutable} '
        'environment=${Platform.environment.length} variables',
      );
      final folder = await ObjectModels.download().debugCacheDirectory(
        testFile,
      );
      final again = await ObjectModels.bundledThenDownload()
          .debugCacheDirectory(otherFile);
      // ignore: avoid_print
      print(
        'APP FOLDER ${Platform.operatingSystem}: core=$folder '
        'path_provider=$support systemTemp=${Directory.systemTemp.path} '
        'exe=${Platform.resolvedExecutable}',
      );
      expect(folder, isNotNull);
      expect(again, folder, reason: 'the same in two providers');
      expect(
        await ObjectModels.bundled().debugCacheDirectory(testFile),
        isNull,
      );
      final env = Platform.environment;
      final String expected;
      if (Platform.isAndroid || Platform.isIOS || Platform.isMacOS) {
        // On macOS this is ~/Library/Application Support/<bundle id>, the
        // id read from the app's Info.plist.
        expected = support;
      } else if (Platform.isWindows) {
        expected = '${env['LOCALAPPDATA']}\\object_detection_example';
      } else {
        final xdg = env['XDG_DATA_HOME'];
        final base = xdg != null && xdg.startsWith('/')
            ? xdg
            : '${env['HOME']}/.local/share';
        expected = '$base/object_detection_example';
      }
      expect(folder, '$expected$tail');
      if (Platform.isMacOS) {
        expect(support, endsWith('/com.hugocornellier.example'));
      }

      // Writable: the cache can create the folder and a file in it.
      await Directory(folder!).create(recursive: true);
      final probe = File('$folder${sep}write_probe.txt');
      await probe.writeAsString('ok', flush: true);
      expect(await probe.readAsString(), 'ok');
      await probe.delete();
    });
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final models = ObjectModels.download(
        hosts: const ['https://models.example.com/object'],
        attemptsPerHost: 2,
        fetcher: _WrongBytesFetcher(),
      );
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.file, testFile);
      expect(error.attempts, hasLength(2));
      expect(
        error.attempts.map((a) => a.reason),
        everyElement(ModelErrorReason.checksumMismatch),
      );
      expect(error.message, contains('models.example.com'));
      expect(await models.isAvailable(testFile), isFalse, reason: 'not cached');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = ObjectModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        fetcher: fetcher,
      );
      expectVerified(testFile, await models.load(testFile).timeout(_noHang));
      expect(fetcher.urls, hasLength(2));
      expect(fetcher.urls.first.host, '127.0.0.1');
      expect(fetcher.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = ObjectModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        fetcher: fetcher,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      // A 404 is not retried: one request per host.
      expect(fetcher.urls, hasLength(2));
      expect(fetcher.urls.first.host, 'raw.githubusercontent.com');
      expect(fetcher.urls.last.host, 'huggingface.co');
    });

    test('a file no configured host serves fails with notFound', () async {
      final models = ObjectModels.download(hosts: [missingFolderHost]);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, testFile);
    });
  });
}

/// The [ObjectModelException] [future] fails with, without hanging.
Future<ObjectModelException> _failure(Future<Object?> future) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<ObjectModelException>());
  return error! as ObjectModelException;
}

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled. It has no
/// asset manifest, so the provider checks each file by loading it.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  static const String _folder = 'assets/object_detection/models/';

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    if (key.startsWith(_folder)) {
      final name = key.substring(_folder.length);
      if (models.contains(name)) {
        served.add(name);
        return rootBundle.load(key);
      }
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

/// The built-in fetcher, recording the URL of each download.
///
/// The loader asks a host again after a failure that may go away (a network
/// error, a timeout, HTTP 408, 429 or 5xx), and the real hosts have those now
/// and then. Such a retry is still the same download, so it is not recorded
/// again. Any other repeated request is, a second one after a 404 included.
class _CountingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();
  final List<Uri> urls = [];
  final Set<Uri> _mayRetry = {};

  int get requests => urls.length;

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    if (!_mayRetry.remove(uri)) urls.add(uri);
    final ModelFetchResponse response;
    try {
      response = await _inner.get(uri);
    } catch (_) {
      _mayRetry.add(uri);
      rethrow;
    }
    final status = response.statusCode;
    if (status == 408 || status == 429 || status >= 500) _mayRetry.add(uri);
    return ModelFetchResponse(
      statusCode: status,
      contentLength: response.contentLength,
      body: response.body.handleError((Object error, StackTrace stack) {
        _mayRetry.add(uri);
        Error.throwWithStackTrace(error, stack);
      }),
    );
  }
}

/// A fetcher that fails every request, to prove a load used no network.
class _ThrowingFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) =>
      throw StateError('network used for $uri');
}

/// A fetcher that answers every request with 1000 wrong bytes.
class _WrongBytesFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async => ModelFetchResponse(
    statusCode: 200,
    contentLength: 1000,
    body: Stream.value(List.filled(1000, 7)),
  );
}
