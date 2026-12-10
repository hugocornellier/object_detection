// The usage map that `download_models --auto` reads must pick exactly the
// files each detector configuration loads (ObjectDetector.modelFilesFor).
// The package library uses dart:ffi (OpenCV, LiteRT), so this runs on the VM.
@TestOn('vm')
library;

import 'package:flutter_test/flutter_test.dart';
import 'package:object_detection/object_detection.dart';
import 'package:object_detection/src/model_loading/core/model_usage_scanner.dart';
import 'package:object_detection/src/model_loading/object_detection_model_manifest.dart';

List<String> _sorted(Iterable<String> files) => files.toList()..sort();

List<String> _scan(String source) {
  final scan = scanModelUsage(objectDetectionModelManifest, {
    'lib/main.dart': source,
  });
  expect(scan.used, isTrue, reason: source);
  return _sorted(scan.files);
}

List<String> get _all => _sorted({
  for (final model in ObjectDetectionModel.values)
    ...ObjectDetector.modelFilesFor(model: model),
});

void main() {
  for (final model in ObjectDetectionModel.values) {
    for (final call in ['ObjectDetector.create', 'ObjectDetector']) {
      final source =
          'final d = await $call(model: ObjectDetectionModel.${model.name});';
      test(source, () {
        expect(
          _scan(source),
          _sorted(ObjectDetector.modelFilesFor(model: model)),
        );
      });
    }
  }

  test('ObjectDetector.create() with the defaults', () {
    expect(
      _scan('final d = await ObjectDetector.create();'),
      _sorted(ObjectDetector.modelFilesFor()),
    );
  });

  test('ObjectDetection.create with the default model', () {
    expect(
      _scan(
        'final m = await ObjectDetection.create('
        'ObjectDetectionModel.efficientDetLite0);',
      ),
      _sorted(ObjectDetector.modelFilesFor()),
    );
  });

  test('the enum shorthand is read as a constant', () {
    expect(
      _scan(
        'final d = await ObjectDetector.create(model: .efficientDetLite2);',
      ),
      _sorted(
        ObjectDetector.modelFilesFor(
          model: ObjectDetectionModel.efficientDetLite2,
        ),
      ),
    );
  });

  test('two-step initialize with Lite2 bundles Lite2 too', () {
    // A bare ObjectDetector() takes the default (Lite0); the Lite2 named in
    // initialize() is found by its token. Both files are kept: conservative,
    // never a missing file at run time.
    final files = _scan(
      'final d = ObjectDetector();\n'
      'await d.initialize(model: ObjectDetectionModel.efficientDetLite2);',
    );
    expect(
      files,
      containsAll(
        ObjectDetector.modelFilesFor(
          model: ObjectDetectionModel.efficientDetLite2,
        ),
      ),
    );
  });

  test('ObjectDetection.create with Lite2 bundles Lite2 too', () {
    final files = _scan(
      'final m = await ObjectDetection.create('
      'ObjectDetectionModel.efficientDetLite2);',
    );
    expect(
      files,
      containsAll(
        ObjectDetector.modelFilesFor(
          model: ObjectDetectionModel.efficientDetLite2,
        ),
      ),
    );
  });

  test('a non-constant choice takes every file it could need', () {
    final scan = scanModelUsage(objectDetectionModelManifest, {
      'lib/main.dart': 'final d = await ObjectDetector.create(model: chosen);',
    });
    expect(_sorted(scan.files), _all);
    expect(scan.reasons.join('\n'), contains('is not a constant'));
  });

  test('a loop over ObjectDetectionModel.values takes every file', () {
    expect(
      _scan(
        'for (final m in ObjectDetectionModel.values) {\n'
        '  await ObjectDetector.create(model: m);\n'
        '}',
      ),
      _all,
    );
  });

  test('every model file of the manifest is reachable from the map', () {
    expect(
      _sorted(objectDetectionModelManifest.files.map((f) => f.name)),
      _all,
    );
  });
}
