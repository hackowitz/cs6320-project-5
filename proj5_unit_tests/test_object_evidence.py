"""Unit tests for Part 4: IoU, cross-class duplicate merging, and the feature vector."""

import numpy as np

from proj5_code.object_evidence import (NUM_DETECTOR_CLASSES, detections_to_feature,
                                        iou, merge_duplicates)


def test_iou():
    """Two squares overlapping in one corner, plus the identical and contained cases.

    For [0,0,10,10] against [5,5,15,15] the shared region is 5x5 = 25 and the union is
    100 + 100 - 25 = 175, so the IoU is 25/175.
    """
    assert np.isclose(iou([0, 0, 10, 10], [5, 5, 15, 15]), 25.0 / 175.0), \
        'expected 25/175 for two 10x10 boxes sharing a 5x5 corner'

    assert np.isclose(iou([0, 0, 4, 4], [0, 0, 4, 4]), 1.0), \
        'a box compared with itself must give exactly 1.0'

    # A small box entirely inside a big one: intersection is the small box.
    assert np.isclose(iou([0, 0, 10, 10], [2, 2, 4, 4]), 4.0 / 100.0), \
        'for a contained box the intersection is the smaller area, the union the larger'

    # Order must not matter.
    assert np.isclose(iou([2, 2, 4, 4], [0, 0, 10, 10]), 4.0 / 100.0), \
        'iou(a, b) and iou(b, a) must agree'


def test_iou_disjoint():
    """Boxes that miss each other give 0.0, and a zero-area box does not divide by zero."""
    assert iou([0, 0, 5, 5], [10, 10, 20, 20]) == 0.0, \
        'boxes that do not touch must give 0.0, not a negative number -- clamp the ' \
        'overlap width and height at zero before multiplying'

    # Edge-to-edge: they share a line, which has no area.
    assert iou([0, 0, 5, 5], [5, 0, 10, 5]) == 0.0, \
        'boxes touching along an edge share zero area'

    assert iou([0, 0, 0, 0], [0, 0, 5, 5]) == 0.0, \
        'a degenerate box makes the union zero; return 0.0 rather than dividing by it'


def test_merge_duplicates():
    """The lower-scoring box of an overlapping pair is dropped, whatever its class."""
    # Box 0 and box 1 are almost the same rectangle (IoU about 0.82) but carry
    # different labels, which is exactly the cross-class duplicate this has to remove.
    # Box 2 is somewhere else entirely and must survive.
    boxes = np.array([[0.0, 0.0, 10.0, 10.0],
                      [0.5, 0.5, 10.5, 10.5],
                      [50.0, 50.0, 60.0, 60.0]])
    labels = np.array([0, 1, 2])

    keep = merge_duplicates(boxes, np.array([0.9, 0.8, 0.7]), labels, iou_threshold=0.7)
    assert sorted(keep.tolist()) == [0, 2], \
        'expected to keep the higher-scoring box of the overlapping pair and the ' \
        'isolated one, got indices {}'.format(keep.tolist())

    # Same geometry, but now the *second* box is the confident one, so it is the one
    # that survives. A solution that just walks the array in order fails this.
    keep = merge_duplicates(boxes, np.array([0.5, 0.9, 0.7]), labels, iou_threshold=0.7)
    assert sorted(keep.tolist()) == [1, 2], \
        'detections must be considered from the highest score down, so with scores ' \
        '[0.5, 0.9, 0.7] box 1 wins and box 0 is dropped; got {}'.format(keep.tolist())

    # A threshold above the pair's actual overlap keeps everything.
    keep = merge_duplicates(boxes, np.array([0.9, 0.8, 0.7]), labels, iou_threshold=0.95)
    assert sorted(keep.tolist()) == [0, 1, 2], \
        'with iou_threshold=0.95 nothing overlaps enough to be dropped'

    # Nothing to do.
    keep = merge_duplicates(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))
    assert keep.size == 0, 'an empty input must give an empty index array'


def test_detections_to_feature():
    """Counts, max confidence and fractional area land in the right three blocks."""
    n = NUM_DETECTOR_CLASSES
    boxes = np.array([[0.0, 0.0, 10.0, 10.0],     # class 0, area 100
                      [0.0, 0.0, 20.0, 20.0],     # class 0, area 400
                      [0.0, 0.0, 10.0, 10.0]])    # class 3, area 100
    scores = np.array([0.9, 0.5, 0.8])
    labels = np.array([0, 0, 3])

    feature = detections_to_feature(boxes, scores, labels, image_hw=(100, 100))

    assert feature.shape == (3 * n,), \
        'feature must be 3 * {} = {} long, got {}'.format(n, 3 * n, feature.shape)

    counts, maxconf, areas = feature[:n], feature[n:2 * n], feature[2 * n:]

    assert counts[0] == 2 and counts[3] == 1, \
        'count block is wrong: expected 2 of class 0 and 1 of class 3'
    assert counts.sum() == 3, 'the counts must sum to the number of detections'

    assert np.isclose(maxconf[0], 0.9), \
        'max-confidence block must take the MAXIMUM over detections of that class ' \
        '(0.9), not the first, last or mean'
    assert np.isclose(maxconf[3], 0.8), 'max confidence for class 3 should be 0.8'
    assert maxconf[1] == 0.0, 'classes with no detections must be left at 0.0'

    # (100 + 400) / (100 * 100) = 0.05 for class 0, 100 / 10000 = 0.01 for class 3.
    assert np.isclose(areas[0], 0.05), \
        'area block must be the SUMMED box area as a fraction of the image area, ' \
        'expected 0.05 for class 0'
    assert np.isclose(areas[3], 0.01), 'expected 0.01 for class 3'

    # Without image_hw there is nothing to normalize by, so the block stays zero.
    no_size = detections_to_feature(boxes, scores, labels, image_hw=None)
    assert np.allclose(no_size[2 * n:], 0.0), \
        'with image_hw=None the area block must stay at zero'
    assert np.allclose(no_size[:2 * n], feature[:2 * n]), \
        'image_hw must not affect the count or max-confidence blocks'


def test_detections_to_feature_empty():
    """An image with no detections gives the all-zero vector, not an error.

    This case is not an edge case to be tidied away -- a good fraction of the scene
    images come back empty, and Q5 is about what the classifier can do with them.
    """
    n = NUM_DETECTOR_CLASSES
    feature = detections_to_feature(np.zeros((0, 4)), np.zeros(0),
                                    np.zeros(0, dtype=int), image_hw=(64, 64))

    assert feature.shape == (3 * n,), 'the empty case must still return the full length'
    assert np.all(feature == 0.0), 'every entry should be zero when nothing was detected'
