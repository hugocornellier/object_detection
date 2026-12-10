// Model loading in a real browser: the web side of
// example/integration_test/model_loading_integration_test.dart (the example
// app is FFI-only, so detection itself cannot run here). Every mode, every
// error reason an app can meet, host fallback, and CORS on the default web
// hosts (raw.githubusercontent.com and Hugging Face).
//
// First bundle one file (mode B, `--models`):
//   dart run object_detection:download_models --models efficientdet_lite0.tflite
// then run it with chromedriver on port 4444:
//   flutter drive --profile --driver=test_driver/integration_test.dart \
//     --target=integration_test/model_loading_web_test.dart \
//     -d web-server --browser-name=chrome

// The harness tests the package's model-loading library on its own; the
// public object_detection.dart library needs FFI.
// ignore_for_file: implementation_imports

import 'package:object_detection/src/model_loading/object_detection_model_loading.dart';
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';

/// The one file the harness bundles.
const String bundledFile = 'efficientdet_lite0.tflite';

/// The file it downloads, and in mode D also excludes.
const String downloadFile = 'efficientdet_lite2.tflite';

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 (with CORS) for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/object_detection/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of the package.
final String huggingFaceHost = ObjectModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

const Duration _noHang = Duration(minutes: 3);

void expectVerified(String name, Uint8List bytes) {
  final entry = ObjectModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Future<void> clearDownloads() => ObjectModels.download().clearCache();

  test('runs in a browser', () {
    expect(kIsWeb, isTrue);
    // GitHub release downloads send no CORS headers, so the web hosts are
    // raw.githubusercontent.com and Hugging Face.
    expect(
      ObjectModels.defaultHosts.where((h) => h.contains('/releases/download/')),
      isEmpty,
    );
  });

  group('B: one file bundled with download_models --models', () {
    test('the bundled file loads and is verified', () async {
      final models = ObjectModels.bundled();
      expect(await models.missing([bundledFile, downloadFile]), [downloadFile]);
      expectVerified(bundledFile, await models.load(bundledFile));
    });

    test('an unbundled file fails with notBundled and the fix', () async {
      final error = await _failure(ObjectModels.bundled().load(downloadFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, downloadFile);
      expect(
        error.message,
        contains(
          'dart run object_detection:download_models --models $downloadFile',
        ),
      );
    });

    test('a missing asset folder fails with notBundled', () async {
      final models = ObjectModels.bundled(
        directory: 'assets/object_detection/not_bundled',
      );
      expect(await models.isAvailable(bundledFile), isFalse);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/object_detection/not_bundled'),
      );
    });
  });

  group('C: downloaded at runtime from the default web hosts', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(httpClient: client);
      final names = [bundledFile, downloadFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
        );
      }
      // The first default web host: raw.githubusercontent.com, with CORS.
      expect(client.urls.map((u) => u.host).toSet(), {
        'raw.githubusercontent.com',
      });
      expect(await models.missing(names), isEmpty);

      // Served from the browser cache: a client that throws is never used.
      final offline = ObjectModels.download(httpClient: _ThrowingClient());
      expectVerified(bundledFile, await offline.load(bundledFile));
      expectVerified(downloadFile, await offline.load(downloadFile));

      await models.remove(bundledFile);
      expect(await models.isAvailable(bundledFile), isFalse);
      expect(await models.isAvailable(downloadFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(downloadFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(httpClient: client);
      final results = await Future.wait([
        models.load(bundledFile),
        models.load(bundledFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(bundledFile, bytes);
      }
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.bundledThenDownload(
        allowedModels: {downloadFile},
        httpClient: client,
      );
      expectVerified(bundledFile, await models.load(bundledFile));
      expect(client.requests, 0, reason: 'bundled: no download');
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.requests, 1, reason: 'downloaded');

      // Not bundled and not allowed: the file is excluded.
      final excluding = ObjectModels.bundledThenDownload(
        allowedModels: {bundledFile},
        httpClient: client,
      );
      final error = await _failure(excluding.load(downloadFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, downloadFile);
      expect(client.requests, 1, reason: 'excluded: no network');
    });
  });

  test('custom loader: the bytes the app supplies', () async {
    final bundled = ObjectModels.bundled();
    final requested = <String>[];
    final models = ObjectModels.custom((name) {
      requested.add(name);
      return bundled.load(name);
    });
    expectVerified(bundledFile, await models.load(bundledFile));
    expect(requested, [bundledFile]);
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
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.attempts, hasLength(2));
      expect(error.message, contains('models.example.com'));
    });

    test('Hugging Face alone serves its file (CORS)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(
        hosts: [huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.single.host, 'huggingface.co');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.map((u) => u.host), ['127.0.0.1', 'huggingface.co']);
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = ObjectModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(client.urls.map((u) => u.host), [
        'raw.githubusercontent.com',
        'huggingface.co',
      ]);
    });

    test('a file no configured host serves fails with notFound', () async {
      final models = ObjectModels.download(hosts: [missingFolderHost]);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notFound);
    });

    test('an unreachable host alone fails with offline and the fix', () async {
      final models = ObjectModels.download(
        hosts: const [unreachableHost],
        attemptsPerHost: 1,
      );
      final error = await _failure(models.load(downloadFile));
      expect(error.reason, ModelErrorReason.offline);
      expect(error.message, contains('CORS'));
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
