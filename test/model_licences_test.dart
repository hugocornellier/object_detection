@TestOn('vm')
library;

import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:object_detection/object_detection.dart';
import 'package:object_detection/src/model_licences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('the registered notice equals the NOTICE file', () {
    expect(objectDetectionModelNotice, File('NOTICE').readAsStringSync());
  });

  test('the compiled-in labels equal the models-v1 labelmap.txt', () async {
    final file = File('assets/models/labelmap.txt').readAsStringSync();
    expect(kObjectDetectionLabels, parseLabelMap(file));
    expect(kObjectDetectionLabels, hasLength(kLabelCount));
    expect(await loadLabelMap(), kObjectDetectionLabels);
  });

  test('the first model load registers the notice once', () async {
    Future<int> registered() async => (await LicenseRegistry.licenses.toList())
        .where((e) => e.packages.contains('object_detection models'))
        .length;

    expect(await registered(), 0);
    final models = ObjectModels.custom(
      (file) async => throw StateError('no model in this test'),
    );
    for (var i = 0; i < 2; i++) {
      await expectLater(
        ObjectDetector().initialize(models: models),
        throwsStateError,
      );
    }
    await expectLater(
      ObjectDetection.create(
        ObjectDetectionModel.efficientDetLite0,
        models: models,
      ),
      throwsStateError,
    );
    expect(await registered(), 1);
    final entry = (await LicenseRegistry.licenses.toList()).firstWhere(
      (e) => e.packages.contains('object_detection models'),
    );
    final text = entry.paragraphs.map((p) => p.text).join('\n');
    expect(text, contains('Apache License, Version 2.0'));
    expect(text, contains('CC BY 4.0'));
  });
}
