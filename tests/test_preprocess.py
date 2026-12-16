"""Tests of image preparation (flip, crop or pad, standardize) and of the describe tool.

Made-up arrays and made-up images only, plus the public sample exam.
"""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from density_finetune.describe import (
    brighter_side,
    crop_loss,
    describe_images,
    main as describe_main,
    smaller_images_of_paired_women,
)
from density_finetune.pairing import LEFT_WITHOUT_NOT_MASKED
from density_finetune.images import VIEWS, load_view, read_image, standardize
from density_finetune.manifest import read_manifest
from density_finetune.preprocess import (
    BRIGHT,
    BRIGHT_BACKGROUND,
    CONSTANT_IMAGE,
    DARK,
    FILE_NOT_FOUND,
    NOT_SINGLE_CHANNEL,
    SMALLER_THAN_INPUT,
    UNCLEAR,
    UNCLEAR_GREY_SCALE,
    NotScorable,
    Preparation,
    ends_of_scale,
    grey_scale_class,
    load_exam_views,
    prepare_view,
)
from density_finetune.synthetic import make_synthetic_dataset
from density_finetune.upstream import upstream_dir


def small(**settings) -> Preparation:
    """A preparation with a small input size (26 by 20), so the arrays in the tests stay small."""
    values = dict(flip_views=(), crop_horizontal="left", smaller_image="not scorable",
                  standardize="after crop", height=26, width=20)
    values.update(settings)
    return Preparation(**values)


def numbered(height, width):
    """An image in which every pixel has a different value."""
    return np.arange(height * width, dtype=np.float32).reshape(height, width)


def test_sample_exam_prepared_as_supplied_equals_the_upstream_loading():
    folder = upstream_dir() / "images"
    paths = {view: folder / f"{view}.png" for view in VIEWS}
    prepared = load_exam_views(paths, Preparation.as_supplied())
    for view in VIEWS:
        assert np.array_equal(prepared[view], load_view(paths[view])), view


def test_only_the_named_views_are_flipped():
    preparation = small(flip_views=("R-CC", "R-MLO"))
    image = numbered(26, 20)
    assert np.array_equal(prepare_view(image, "L-CC", preparation), standardize(image))
    assert np.array_equal(prepare_view(image, "R-CC", preparation), standardize(image[:, ::-1]))
    assert np.array_equal(prepare_view(image, "R-MLO", preparation), standardize(image[:, ::-1]))


def test_the_flip_happens_before_the_crop():
    """A right view with its content on the right ends with that content inside a left crop."""
    preparation = small(flip_views=("R-CC", "R-MLO"))
    image = numbered(26, 30)
    expected = standardize(image[:, ::-1][:, :20])
    assert np.array_equal(prepare_view(image, "R-CC", preparation), expected)


@pytest.mark.parametrize("side, columns", [("left", slice(0, 20)), ("center", slice(2, 22)),
                                           ("right", slice(4, 24))])
def test_the_crop_is_taken_from_the_named_side_and_centered_vertically(side, columns):
    image = numbered(30, 24)  # 4 rows and 4 columns to spare
    prepared = prepare_view(image, "L-CC", small(crop_horizontal=side))
    assert prepared.shape == (26, 20)
    assert np.array_equal(prepared, standardize(image[2:28, columns]))


def test_no_resizing_ever_happens():
    """A much larger image gives a crop of its own pixels, not a reduced copy."""
    image = numbered(260, 200)
    prepared = prepare_view(image, "L-CC", small())
    assert np.array_equal(prepared, standardize(image[117:143, 0:20]))


@pytest.mark.parametrize("shape", [(25, 20), (26, 19), (10, 40)])
def test_a_smaller_image_is_not_scorable_when_the_setting_says_so(shape):
    with pytest.raises(NotScorable) as error:
        prepare_view(numbered(*shape) + 1, "L-CC", small(smaller_image="not scorable"))
    assert error.value.reason == SMALLER_THAN_INPUT


def test_a_smaller_image_is_padded_with_zeros_away_from_the_crop_side():
    image = numbered(22, 16) + 1  # no zeros of its own
    cut = np.zeros((26, 20), dtype=np.float32)
    cut[2:24, 0:16] = image
    prepared = prepare_view(image, "L-CC", small(smaller_image="pad"))
    assert np.array_equal(prepared, standardize(cut))

    cut_right = np.zeros((26, 20), dtype=np.float32)
    cut_right[2:24, 4:20] = image
    prepared = prepare_view(image, "L-CC", small(smaller_image="pad", crop_horizontal="right"))
    assert np.array_equal(prepared, standardize(cut_right))


def test_standardizing_before_the_crop_uses_the_whole_image():
    image = numbered(30, 24)
    whole = image.astype(np.float32)
    expected = (whole[2:28, 0:20] - whole.mean()) / whole.std()
    before = prepare_view(image, "L-CC", small(standardize="before crop"))
    after = prepare_view(image, "L-CC", small(standardize="after crop"))
    assert np.allclose(before, expected)
    assert not np.allclose(before, after)
    assert after.mean() == pytest.approx(0, abs=1e-4)


def test_images_that_cannot_be_prepared_give_a_reason(tmp_path):
    with pytest.raises(NotScorable) as error:
        prepare_view(np.zeros((26, 20, 3)), "L-CC", small())
    assert error.value.reason == NOT_SINGLE_CHANNEL

    with pytest.raises(NotScorable) as error:
        prepare_view(np.full((26, 20), 7.0), "L-CC", small())
    assert error.value.reason == CONSTANT_IMAGE

    with pytest.raises(NotScorable) as error:
        load_exam_views({view: tmp_path / f"{view}.png" for view in VIEWS}, small())
    assert error.value.reason == FILE_NOT_FOUND
    assert str(tmp_path) not in str(error.value)


def test_settings_must_be_given_and_must_be_allowed():
    with pytest.raises(TypeError):
        Preparation()  # no setting has a default
    with pytest.raises(ValueError, match="flip_views"):
        small(flip_views=("RCC",))
    with pytest.raises(ValueError, match="crop_horizontal"):
        small(crop_horizontal="middle")
    with pytest.raises(ValueError, match="smaller_image"):
        small(smaller_image="resize")
    with pytest.raises(ValueError, match="standardize"):
        small(standardize="never")
    assert small(flip_views=["R-CC"]).as_record()["flip_views"] == ["R-CC"]


def test_describe_counts_sizes_and_sides_by_view(tmp_path):
    manifest_path = make_synthetic_dataset(tmp_path, n_women=3, exams_per_woman=2,
                                           height=64, width=48, right_views_mirrored=True)
    report = describe_images(read_manifest(manifest_path))

    assert report["exams described"] == 6
    for view in VIEWS:
        by_view = report["by view"][view]
        assert by_view["images by mode and size"] == {"mode L, 48 wide by 64 high": 6}
        expected_side = "right" if view.startswith("R-") else "left"
        assert by_view["images by side of the brighter third"] == {expected_side: 6}
        assert by_view["images that could not be opened"] == 0
    assert "SYN-" not in repr(report) and ".png" not in repr(report)


def test_sixteen_bit_files_are_read_as_stored_and_standardize_like_their_eight_bit_twins(tmp_path):
    (tmp_path / "eight").mkdir()
    (tmp_path / "sixteen").mkdir()
    eight = make_synthetic_dataset(tmp_path / "eight", n_women=1, exams_per_woman=1,
                                   height=64, width=48)
    sixteen = make_synthetic_dataset(tmp_path / "sixteen", n_women=1, exams_per_woman=1,
                                     height=64, width=48, sixteen_bit=True)
    path_8 = read_manifest(eight).exams[0].image_paths["L-CC"]
    path_16 = read_manifest(sixteen).exams[0].image_paths["L-CC"]

    stored = read_image(path_16)
    assert stored.dtype == np.uint16 and stored.max() > 255
    assert np.array_equal(stored, read_image(path_8).astype(np.uint16) * 16)
    assert np.allclose(load_view(path_16), load_view(path_8), atol=1e-5)

    report = describe_images(read_manifest(sixteen))["by view"]["L-CC"]
    assert report["images by mode and size"] == {"mode I;16, 48 wide by 64 high": 1}
    assert report["images by side of the brighter third"] == {"left": 1}
    assert report["median stored value of the darker third, over images"]["median"] == 0.0
    # No minimum and no maximum of a value per image.
    assert "largest stored value of an image, over images" not in report
    assert set(report["median stored value of the darker third, over images"]) == {
        "lower quartile", "median", "upper quartile"}
    with_bits = describe_images(read_manifest(sixteen), value_bits=12)["by view"]["L-CC"]
    against = with_bits["images by their largest stored value, against the full scale of 4095"]
    assert against["above it"] == 0 and against["below it"] + against["at it"] == 1


def test_describe_prints_images_exactly_and_can_sample(tmp_path):
    """Images by view and size describe the images, so a small count is
    printed as it is, whatever the minimum cell."""
    manifest_path = make_synthetic_dataset(tmp_path, n_women=3, exams_per_woman=2,
                                           height=64, width=48)
    report = describe_images(read_manifest(manifest_path), sample=2, seed=1, min_cell=5)
    assert report["exams described"] == 2
    assert report["by view"]["L-CC"]["images by mode and size"] == {
        "mode L, 48 wide by 64 high": 2
    }


def test_flipping_the_right_views_brings_mirrored_made_up_exams_to_one_side(tmp_path):
    manifest_path = make_synthetic_dataset(tmp_path, n_women=1, exams_per_woman=1,
                                           height=64, width=48, right_views_mirrored=True)
    exam = read_manifest(manifest_path).exams[0]
    assert brighter_side(read_image(exam.image_paths["R-CC"])) == "right"

    preparation = Preparation(flip_views=("R-CC", "R-MLO"), crop_horizontal="left",
                              smaller_image="not scorable", standardize="after crop",
                              height=64, width=48)
    prepared = load_exam_views(exam.image_paths, preparation)
    assert {brighter_side(prepared[view]) for view in VIEWS} == {"left"}


def test_what_the_crop_removes_is_measured_after_the_flip_by_view_size_and_implant(tmp_path):
    """Made-up images are 48 wide with "tissue" on 28 columns: at the left, or at the right in
    the mirrored right views. A crop 30 wide from the left keeps all of it only once the right
    views are flipped."""
    manifest = read_manifest(make_synthetic_dataset(
        tmp_path, n_women=2, exams_per_woman=2, height=64, width=48, right_views_mirrored=True))

    def setting(flip_views, width=30):
        return Preparation(flip_views=flip_views, crop_horizontal="left",
                           smaller_image="not scorable", standardize="after crop",
                           height=64, width=width)

    flipped = crop_loss(manifest, setting(("R-CC", "R-MLO")), value_bits=8)
    assert flipped["a pixel is not background above the stored value"] == pytest.approx(12.75)
    for view in VIEWS:
        for status in ("implant", "no implant"):
            cell = flipped["by view and implant status"][view][status]
            assert cell["images measured"] == 2 and cell["images cut"] == 0
            assert cell["share removed"]["median"] == 0.0
    assert set(flipped["by pixel size and implant status"]) == {"48 wide by 64 high"}
    assert flipped["by pixel size and implant status"]["48 wide by 64 high"]["implant"][
        "images measured"] == 8

    not_flipped = crop_loss(manifest, setting(()), value_bits=8)
    assert not_flipped["by view and implant status"]["L-CC"]["implant"]["images cut"] == 0
    right = not_flipped["by view and implant status"]["R-CC"]["no implant"]
    assert right["images cut"] == 2
    assert right["share removed"]["median"] == pytest.approx(18 / 28, abs=0.01)

    assert right["images cut, by where the crop removes it"] == {
        "above the crop": 0, "below the crop": 0, "left of the crop": 0, "right of the crop": 2}

    narrow = crop_loss(manifest, setting(("R-CC", "R-MLO"), width=20), value_bits=8)
    assert narrow["by view and implant status"]["L-MLO"]["no implant"]["images cut"] == 2

    # A crop 40 rows high, centered, of images 64 high whose made-up tissue fills every row:
    # 12 of 64 rows are lost above and 12 below, and nothing at the sides.
    short = Preparation(flip_views=("R-CC", "R-MLO"), crop_horizontal="left",
                        smaller_image="not scorable", standardize="after crop",
                        height=40, width=30)
    cell = crop_loss(manifest, short, value_bits=8)["by view and implant status"]["L-CC"][
        "no implant"]
    assert cell["images cut, by where the crop removes it"] == {
        "above the crop": 2, "below the crop": 2, "left of the crop": 0, "right of the crop": 0}
    where = cell["share removed, by where the crop removes it"]
    assert where["above the crop"]["median"] == pytest.approx(12 / 64, abs=0.01)
    assert where["below the crop"]["median"] == pytest.approx(12 / 64, abs=0.01)
    assert where["right of the crop"] == {
        "median": 0.0, "upper quartile": 0.0, "95th percentile": 0.0}
    assert cell["share removed"]["median"] == pytest.approx(24 / 64, abs=0.01)
    # The crop report is of images: a minimum cell changes nothing.
    exact = crop_loss(manifest, short, value_bits=8, min_cell=5)[
        "by view and implant status"]["L-CC"]["no implant"]
    assert exact == cell

    too_big = crop_loss(manifest, setting((), width=60), value_bits=8)
    cell = too_big["by view and implant status"]["L-CC"]["implant"]
    assert cell["images measured"] == 0
    assert cell["images smaller than the crop (not measured)"] == 2

    assert crop_loss(manifest, setting(()), value_bits=4)[
        "images with a stored value above the full scale (the bit depth is then wrong)"] == 16
    assert "SYN-" not in repr(flipped) and ".png" not in repr(flipped)


def test_the_share_removed_from_one_image_is_the_measure_of_the_crop_report():
    from density_finetune.describe import share_the_crop_removes

    image = np.zeros((10, 10), dtype=np.uint8)
    image[:, :8] = 100                       # "breast" in the left eight columns of ten
    keeps_six = small(height=10, width=6)
    assert share_the_crop_removes(image, "L-CC", keeps_six, 8) == pytest.approx(0.25)
    # Flipped first, the breast is on the right, and the crop from the left keeps four columns.
    flipped = small(height=10, width=6, flip_views=("L-CC",))
    assert share_the_crop_removes(image, "L-CC", flipped, 8) == pytest.approx(0.5)
    assert share_the_crop_removes(image, "L-CC", small(height=12, width=6), 8) is None  # smaller
    assert share_the_crop_removes(np.zeros((10, 10), dtype=np.uint8), "L-CC", keeps_six, 8) is None


def test_describe_command_adds_the_crop_report_when_given_a_setting(tmp_path, capsys):
    manifest_path = make_synthetic_dataset(tmp_path, n_women=1, exams_per_woman=1,
                                           height=64, width=48)
    setting = tmp_path / "small.toml"
    setting.write_text(
        'name = "small"\nimage_source = "made-up"\nimage_mode = "L"\nvalue_bits = 8\nlimitation = ""\n'
        'flip_views = []\ncrop_horizontal = "left"\n'
        'smaller_image = "not scorable"\nstandardize = "after crop"\nheight = 64\nwidth = 30\n',
        encoding="utf-8")
    describe_main(["--manifest", str(manifest_path), "--input-setting", str(setting),
                   "--value-bits", "8"])
    printed = capsys.readouterr().out
    assert '"what the crop removes"' in printed and '"name": "small"' in printed
    assert "SYN-" not in printed and str(tmp_path) not in printed

    # The setting supplies the bit depth; a different one on the command line is refused.
    describe_main(["--manifest", str(manifest_path), "--input-setting", str(setting)])
    assert '"bit depth of the pixel values": 8' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        describe_main(["--manifest", str(manifest_path), "--input-setting", str(setting),
                       "--value-bits", "12"])


def test_the_grey_scale_classes_follow_the_two_shares():
    assert grey_scale_class(0.40, 0.20) == DARK          # at least twice
    assert grey_scale_class(0.40, 0.21) == UNCLEAR
    assert grey_scale_class(0.20, 0.40) == BRIGHT
    assert grey_scale_class(0.21, 0.40) == UNCLEAR
    assert grey_scale_class(0.30, 0.0) == DARK
    assert grey_scale_class(0.0, 0.01) == BRIGHT
    assert grey_scale_class(0.0, 0.0) == UNCLEAR         # no pixel at either end
    # The ends are the lowest and the highest twentieth of the scale the bit depth gives.
    image = np.array([[0, 12, 13, 242], [244, 255, 100, 100]], dtype=np.uint8)
    assert ends_of_scale(image, 8) == (2 / 8, 2 / 8)
    assert ends_of_scale(image.astype(np.uint16) * 16, 12) == (2 / 8, 2 / 8)


def test_a_bright_image_makes_its_exam_not_scorable_and_an_unclear_one_is_marked(tmp_path):
    manifest_path = make_synthetic_dataset(tmp_path, n_women=1, exams_per_woman=1,
                                           height=64, width=48)
    paths = read_manifest(manifest_path).exams[0].image_paths
    plain = small(height=64, width=48)
    marks = set()
    as_stored = load_exam_views(paths, plain, value_bits=8, marks=marks)
    assert marks == set()

    halves = np.zeros((64, 48), dtype=np.uint8)
    halves[:, 24:] = 255
    Image.fromarray(halves).save(paths["R-CC"])
    views = load_exam_views(paths, plain, value_bits=8, marks=marks)
    assert marks == {UNCLEAR_GREY_SCALE}
    np.testing.assert_array_equal(views["L-CC"], as_stored["L-CC"])

    Image.fromarray(255 - np.asarray(Image.open(paths["L-CC"]))).save(paths["L-CC"])
    with pytest.raises(NotScorable) as problem:
        load_exam_views(paths, plain, value_bits=8)
    assert problem.value.reason == BRIGHT_BACKGROUND
    # Without a bit depth the classes are not looked at, and nothing is ever inverted.
    assert set(load_exam_views(paths, plain)) == set(VIEWS)


def test_describe_counts_the_paired_women_with_an_image_smaller_than_the_crop(tmp_path, capsys):
    """Five made-up paired women, each with two exams without an implant and then
    two with; images 64 high by 48 wide and a crop of 64 by 40."""
    manifest_path = make_synthetic_dataset(tmp_path, n_women=5, height=64, width=48,
                                           implant_patterns=("0011",))
    images = tmp_path / "images"

    def shrink(exam_key, view="L-MLO"):
        Image.fromarray(np.full((64, 30), 9, dtype=np.uint8)).save(
            images / f"{exam_key}_{view}.png")

    shrink("SYN-W0001-E2")                      # in her pair: the pair moves to E1
    shrink("SYN-W0002-E1")                      # not in her pair: it stays
    shrink("SYN-W0003-E3"), shrink("SYN-W0003-E4")   # both implant exams: no pair is left
    shrink("SYN-W0004-E3", view="R-CC")         # in her pair: the pair moves to E4
    setting = small(height=64, width=40)
    report = smaller_images_of_paired_women(read_manifest(manifest_path), setting)
    assert report["exams of the paired women examined (all of them, with one image per view)"] == 20
    assert report["such exams of the paired women, by implant status"] == {
        "no implant": 2, "implant": 3}
    assert report["women with such an exam, by its implant status"] == {
        "no implant": 2, "implant": 2}
    assert report["(1) paired women with any such exam"] == 4
    assert report["(2) of (1), women whose pair moves to another exam of the same run"] == 2
    assert report["of (2), women whose pair is on the line without the pairs on two scales after the "
                  "move"] == 2
    assert report["(3) of (1), women left with no primary pair"] == 1
    assert report["of (1), women whose pair holds no such exam and stays as it is"] == 1
    assert report["of (1), women with no primary pair from the manifest alone"] == 0
    assert report[LEFT_WITHOUT_NOT_MASKED] == 1

    # Small counts are written in words, but never the count that makes the pairs wait.
    masked = smaller_images_of_paired_women(read_manifest(manifest_path), setting, min_cell=5)
    assert masked["(1) paired women with any such exam"] == "fewer than 5"
    assert masked[LEFT_WITHOUT_NOT_MASKED] == 1

    # The command prints it with the crop report, and no key.
    file = tmp_path / "small.toml"
    file.write_text(
        'name = "small"\nimage_source = "made-up"\nimage_mode = "L"\nvalue_bits = 8\n'
        'limitation = ""\nflip_views = []\ncrop_horizontal = "left"\n'
        'smaller_image = "not scorable"\nstandardize = "after crop"\nheight = 64\nwidth = 40\n',
        encoding="utf-8")
    describe_main(["--manifest", str(manifest_path), "--input-setting", str(file),
                   "--sample", "2"])
    printed = capsys.readouterr().out
    assert "SYN-" not in printed and str(tmp_path) not in printed
    assert json.loads(printed)["paired women and images smaller than the crop"][
        "(1) paired women with any such exam"] == 4


def test_files_holding_values_above_the_stated_bit_depth_are_counted(tmp_path, capsys):
    """A folder said to hold 8-bit images in which the files are 16-bit: every image is counted."""
    manifest_path = make_synthetic_dataset(tmp_path, n_women=1, exams_per_woman=2,
                                           height=64, width=48, sixteen_bit=True)
    manifest = read_manifest(manifest_path)
    as_8 = describe_images(manifest, value_bits=8)["by view"]["L-CC"]
    assert as_8["images by their largest stored value, against the full scale of 255"] == {
        "below it": 0, "at it": 0, "above it": 2}
    assert as_8["images by mode and size"] == {"mode I;16, 48 wide by 64 high": 2}
    as_12 = describe_images(manifest, value_bits=12)["by view"]["L-CC"]
    assert as_12["images by their largest stored value, against the full scale of 4095"][
        "above it"] == 0
    assert not any("largest stored value" in key
                   for key in describe_images(manifest)["by view"]["L-CC"])

    describe_main(["--manifest", str(manifest_path), "--value-bits", "8"])
    assert '"above it": 2' in capsys.readouterr().out


def test_which_way_the_grey_scale_runs_is_counted_from_the_images(tmp_path, capsys):
    """Check 7: made-up images stored the usual way, and one exam stored as a negative."""
    manifest_path = make_synthetic_dataset(tmp_path, n_women=2, exams_per_woman=2,
                                           height=64, width=48)
    report = describe_images(read_manifest(manifest_path), value_bits=8)
    grey = report["which way the grey scale runs"]
    assert grey["images with a bright background, in all"] == 0
    cell = grey["by all images and implant status"]["all images"]["no implant"]
    assert cell["images"] == 8 and cell["images with a bright background"] == 0
    # The made-up background is 40% of each image, at 0.
    low = cell["share of pixels in the lowest twentieth of the scale, over images"]
    assert low["median"] == pytest.approx(0.4, abs=0.03)
    assert set(low) == {"lower quartile", "median", "upper quartile", "95th percentile"}
    # By implant status alone the table is of images: every quantile, whatever the minimum.
    few = describe_images(read_manifest(manifest_path), value_bits=8, min_cell=5)[
        "which way the grey scale runs"]["by all images and implant status"]["all images"][
        "no implant"]["share of pixels in the lowest twentieth of the scale, over images"]
    assert few == low

    # One exam with an implant is rewritten as its negative, and a made-up column records a
    # sign for every image: "+1" on that exam, "-1" or blank elsewhere.
    for path in (tmp_path / "images").glob("SYN-W0001-E2_*.png"):
        Image.fromarray(255 - np.asarray(Image.open(path))).save(path)
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["sign"] = ("+1" if row["exam_key"] == "SYN-W0001-E2"
                       else "" if row["woman_key"] == "SYN-W0002" and row["implant"] == "0"
                       else "-1")
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    describe_main(["--manifest", str(manifest_path), "--value-bits", "8", "--by", "sign"])
    printed = capsys.readouterr().out
    assert "SYN-" not in printed and ".png" not in printed
    grey = json.loads(printed)["images"]["which way the grey scale runs"]
    assert grey["images with a bright background, in all"] == 4
    assert grey["images that are unclear, in all"] == 0
    table = grey["by sign and implant status"]
    assert set(table) == {"+1", "-1", "blank"}
    assert table["+1"]["implant"]["images"] == 4
    assert table["+1"]["implant"]["images with a bright background"] == 4
    assert table["+1"]["implant"]["images with a dark background"] == 0
    assert table["-1"]["implant"]["images with a dark background"] == 4
    assert table["-1"]["implant"]["images that are unclear"] == 0
    assert table["-1"]["implant"]["images with a bright background"] == 0
    assert table["-1"]["no implant"]["images"] == 4
    assert table["blank"]["no implant"] == {**table["blank"]["no implant"], "images": 4,
                                            "images with a bright background": 0}

    # By implant status alone the counts are of images: exact whatever the minimum cell.
    exact = describe_images(read_manifest(manifest_path), value_bits=8, min_cell=5)[
        "which way the grey scale runs"]
    assert exact["images with a bright background, in all"] == 4
    assert exact["by all images and implant status"]["all images"]["implant"][
        "images with a bright background"] == 4
    # Cut by a column given with --by, which may describe the women, small cells are
    # written in words and their summaries withheld.
    from density_finetune.describe import read_column
    masked = describe_images(read_manifest(manifest_path), value_bits=8, min_cell=5,
                             groups=read_column(manifest_path, "sign"), group_name="sign")[
        "which way the grey scale runs"]
    assert masked["images with a bright background, in all"] == 4
    assert masked["by sign and implant status"]["+1"]["implant"][
        "images with a bright background"] == "fewer than 5"

    with pytest.raises(SystemExit):
        describe_main(["--manifest", str(manifest_path), "--by", "sign"])
    with pytest.raises(SystemExit, match="no column named lut"):
        describe_main(["--manifest", str(manifest_path), "--value-bits", "8", "--by", "lut"])


def test_describe_counts_the_images_with_a_raised_third_opposite_the_breast(tmp_path):
    """Check 3: the images whose median in the third opposite the breast
    is at or above the background threshold, by implant status and set."""
    import numpy as np
    from PIL import Image

    manifest = read_manifest(make_synthetic_dataset(tmp_path, n_women=3, exams_per_woman=2,
                                                    height=64, width=48))
    name = "the third opposite the breast (side check)"
    under = ("such images are under 1% of the images of that implant status (the threshold "
             "is kept; otherwise it needs another look)")
    assert name not in describe_images(manifest)             # it needs the bit depth
    report = describe_images(manifest, value_bits=8)[name]
    assert report["a pixel is not background above the stored value"] == 12.75
    assert report["such images, by implant status"] == {"implant": 0, "no implant": 0}
    assert report[under] == {"implant": True, "no implant": True}
    cells = report["images measured and such images, by implant status and set"]
    assert sum(cell["images measured"] for by_set in cells.values()
               for cell in by_set.values()) == 6 * 4

    # One image with no dark side at all: its far third is above the threshold.
    exam = manifest.exams[0]
    Image.fromarray(np.full((64, 48), 200, dtype=np.uint8)).save(exam.image_paths["L-CC"])
    report = describe_images(manifest, value_bits=8)[name]
    assert report["such images, by implant status"][exam.implant_status] == 1
    assert report[under][exam.implant_status] is False
    # By implant status the count is of images, exact; by set it describes the women
    # and a count of 1 to 4 is given in words. Whether it is under 1% is still said.
    masked = describe_images(manifest, value_bits=8, min_cell=5)[name]
    assert masked["such images, by implant status"][exam.implant_status] == 1
    assert masked[under][exam.implant_status] is False
    by_set = masked["images measured and such images, by implant status and set"][
        exam.implant_status]
    assert "fewer than 5" in [cell["such images"] for cell in by_set.values()]
