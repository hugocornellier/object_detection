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

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';
import 'package:object_detection/object_detection.dart';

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
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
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
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(httpClient: client);
      final names = [testFile, otherFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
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
      final requests = client.requests;
      expect(requests, 2);

      // Served from the cache: a client that throws is never used.
      final offline = ObjectModels.download(httpClient: _ThrowingClient());
      expectVerified(testFile, await offline.load(testFile));
      expectVerified(otherFile, await offline.load(otherFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(client.requests, requests);

      await models.remove(testFile);
      expect(await models.isAvailable(testFile), isFalse);
      expect(await models.isAvailable(otherFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(otherFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(httpClient: client);
      final results = await Future.wait([
        models.load(testFile),
        models.load(testFile),
        models.load(testFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(testFile, bytes);
      }
    });

    test('detection works with downloads into a fresh cache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final result = await runDetection(
        ObjectModels.download(httpClient: client),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
      // Lazy: only the file the default model needs is downloaded.
      expect(client.urls.map((u) => u.pathSegments.last), [testFile]);
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.bundledThenDownload(
        bundle: _SubsetBundle({testFile}),
        allowedModels: {otherFile},
        httpClient: client,
      );

      expectVerified(testFile, await models.load(testFile));
      expect(client.requests, 0, reason: 'bundled: no download');

      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.requests, 1, reason: 'downloaded');

      // Nothing bundled and nothing allowed: the file is excluded.
      final excluded = ObjectModels.bundledThenDownload(
        bundle: _SubsetBundle(const {}),
        allowedModels: {otherFile},
        httpClient: client,
      );
      final error = await _failure(excluded.load(testFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, testFile);
      expect(error.message, contains('excluded'));
      expect(client.requests, 1, reason: 'excluded: no network');

      // The detector needs the excluded model, so it fails the same way.
      final detection = await _failure(runDetection(excluded));
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(client.requests, 1, reason: 'excluded: still no network');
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

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final wrong = MockClient(
        (request) async => http.Response.bytes(List.filled(1000, 7), 200),
      );
      final models = ObjectModels.download(
        hosts: const ['https://models.example.com/object'],
        attemptsPerHost: 2,
        httpClient: wrong,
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
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(testFile, await models.load(testFile).timeout(_noHang));
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, '127.0.0.1');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      // A 404 is not retried: one request per host.
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, 'raw.githubusercontent.com');
      expect(client.urls.last.host, 'huggingface.co');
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

/// A real HTTP client that records the URLs it requests.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  final List<Uri> urls = [];

  int get requests => urls.length;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    urls.add(request.url);
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

/// A client that fails every request, to prove a load used no network.
class _ThrowingClient extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      throw StateError('network used for ${request.url}');
}
