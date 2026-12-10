import 'package:flutter_test/flutter_test.dart';
import 'package:object_detection/object_detection.dart';

void main() {
  group('generateEfficientDetAnchorsFlat', () {
    test('produces the anchor count each model expects', () {
      expect(
        generateEfficientDetAnchorsFlat(
              imageSize: kEfficientDetLite0Size,
            ).length ~/
            4,
        19206,
      );
      expect(
        generateEfficientDetAnchorsFlat(
              imageSize: kEfficientDetLite2Size,
            ).length ~/
            4,
        37629,
      );
    });

    test('is element-for-element identical to the nested-list generator', () {
      for (final size in [kEfficientDetLite0Size, kEfficientDetLite2Size]) {
        final flat = generateEfficientDetAnchorsFlat(imageSize: size);
        final nested = generateEfficientDetAnchors(imageSize: size);
        expect(nested.length, flat.length ~/ 4, reason: 'size $size');
        for (int i = 0; i < nested.length; i++) {
          for (int j = 0; j < 4; j++) {
            expect(
              nested[i][j],
              flat[i * 4 + j],
              reason: 'size $size, anchor $i, component $j',
            );
          }
        }
      }
    });

    test('emits normalized centers and positive extents', () {
      final flat = generateEfficientDetAnchorsFlat(
        imageSize: kEfficientDetLite0Size,
      );
      for (int i = 0; i < flat.length; i += 4) {
        expect(flat[i], inInclusiveRange(0.0, 1.0), reason: 'cx at anchor $i');
        expect(
          flat[i + 1],
          inInclusiveRange(0.0, 1.0),
          reason: 'cy at anchor $i',
        );
        expect(flat[i + 2], greaterThan(0.0), reason: 'w at anchor $i');
        expect(flat[i + 3], greaterThan(0.0), reason: 'h at anchor $i');
      }
    });

    // Golden values from MediaPipe: its object detector does not compute
    // these anchors, it reads the FixedAnchor list stored in each model's
    // TFLITE_METADATA (SsdAnchorsOptions.fixed_anchors_schema). The values
    // below were read from efficientdet_lite0.tflite (sha256 40338edf...) and
    // efficientdet_lite2.tflite (sha256 ad2abbf2...), reordered to
    // [cx, cy, w, h]. All 19206 and 37629 generated anchors match that list
    // within 1.4e-7 (checked offline against the full list); the samples and
    // per-component sums below pin it here. 2.0.0 fixed the generator, which
    // used 4 * 2^level / imageSize as the base side instead of 3 / fm.
    const goldens = <int, Map<int, List<double>>>{
      kEfficientDetLite0Size: {
        0: [0.0125, 0.0125, 0.075, 0.075],
        1: [0.0125, 0.0125, 0.10606602, 0.053033009],
        2: [0.0125, 0.0125, 0.053033009, 0.10606602],
        4: [0.0125, 0.0125, 0.13363481, 0.066817403],
        8: [0.0125, 0.0125, 0.084184654, 0.16836929],
        9: [0.0375, 0.0125, 0.075, 0.075],
        9603: [0.6875, 0.6625, 0.075, 0.075],
        19197: [0.83333333, 0.83333333, 1.0, 1.0],
        19205: [0.83333333, 0.83333333, 1.122462, 2.2449241],
      },
      kEfficientDetLite2Size: {
        0: [0.0089285714, 0.0089285714, 0.053571429, 0.053571429],
        1: [0.0089285714, 0.0089285714, 0.075761437, 0.037880719],
        2: [0.0089285714, 0.0089285714, 0.037880719, 0.075761437],
        4: [0.0089285714, 0.0089285714, 0.095453434, 0.047726717],
        8: [0.0089285714, 0.0089285714, 0.060131896, 0.12026379],
        9: [0.026785714, 0.0089285714, 0.053571429, 0.053571429],
        18814: [0.33035714, 0.66964286, 0.095453434, 0.047726717],
        37620: [0.875, 0.875, 0.75, 0.75],
        37628: [0.875, 0.875, 0.84184647, 1.6836932],
      },
    };
    const goldenSums = <int, List<double>>{
      kEfficientDetLite0Size: [9603.0, 9603.0, 2810.041514, 2810.041514],
      kEfficientDetLite2Size: [18814.5, 18814.5, 3926.852828, 3926.852828],
    };

    test('matches the anchors stored in the MediaPipe model metadata', () {
      for (final size in goldens.keys) {
        final flat = generateEfficientDetAnchorsFlat(imageSize: size);
        goldens[size]!.forEach((i, want) {
          for (int j = 0; j < 4; j++) {
            expect(
              flat[i * 4 + j],
              closeTo(want[j], 1e-6),
              reason: 'size $size, anchor $i, component $j',
            );
          }
        });
        final sums = List<double>.filled(4, 0);
        for (int i = 0; i < flat.length; i++) {
          sums[i % 4] += flat[i];
        }
        for (int j = 0; j < 4; j++) {
          expect(
            sums[j],
            closeTo(goldenSums[size]![j], 1e-2),
            reason: 'size $size, sum of component $j',
          );
        }
      }
    });

    test('anchor box area grows with pyramid level', () {
      // P3 anchors (stride 8) come first and must be smaller than the P7
      // anchors (stride 128) that come last.
      final flat = generateEfficientDetAnchorsFlat(
        imageSize: kEfficientDetLite0Size,
      );
      final firstArea = flat[2] * flat[3];
      final lastArea = flat[flat.length - 2] * flat[flat.length - 1];
      expect(lastArea, greaterThan(firstArea));
    });
  });
}
