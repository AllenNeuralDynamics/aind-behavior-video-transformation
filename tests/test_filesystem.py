"""Tests methods in filesystem module."""

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from aind_behavior_video_transformation.filesystem import (
    create_symlinks,
    matches_file_filter,
    transform_directory,
)


class TestModule(unittest.TestCase):
    """Tests methods in module"""

    @classmethod
    def setUpClass(cls):
        """Set up class with some mocked os.walk outputs."""

        cls.example_ffmpeg_args = (
            "",
            '-vf "scale=out_color_matrix=bt709:out_range=full:sws_dither=none,'
            "format=yuv420p10le,colorspace=ispace=bt709:all=bt709:dither=none,"
            'scale=out_range=tv:sws_dither=none,format=yuv420p" -c:v libx264 '
            "-preset veryslow -crf 18 -pix_fmt yuv420p -metadata "
            'author="Allen Institute for Neural Dynamics" '
            "-movflags +faststart+write_colr",
        )
        cls.example_src = Path("behavior-videos")
        cls.example_directory_walk_vr_foraging = [
            (
                "behavior-videos",
                ["FaceCamera", "FrontCamera", "SideCamera"],
                [],
            ),
            (
                str(Path("behavior-videos") / "FaceCamera"),
                [],
                ["metadata.csv", "video.mp4"],
            ),
            (
                str(Path("behavior-videos") / "FrontCamera"),
                [],
                ["metadata.csv", "video.mp4"],
            ),
            (
                str(Path("behavior-videos") / "SideCamera"),
                [],
                ["metadata.csv", "video.mp4"],
            ),
        ]
        cls.example_directory_walk_chronic_ephys = [
            ("behavior-videos", ["TopCamera"], []),
            (
                str(Path("behavior-videos") / "TopCamera"),
                [],
                [
                    "TopCamera_2025-05-13T19-00-00.csv",
                    "TopCamera_2025-05-13T19-00-00.mp4",
                    "TopCamera_2025-05-13T20-00-00.csv",
                    "TopCamera_2025-05-13T20-00-00.mp4",
                ],
            ),
        ]

    @patch("aind_behavior_video_transformation.filesystem.walk")
    @patch("pathlib.Path.mkdir")
    @patch("aind_behavior_video_transformation.filesystem.symlink")
    def test_transform_directory(
        self,
        mock_symlink: MagicMock,
        mock_mkdir: MagicMock,
        mock_walk: MagicMock,
    ):
        """Tests transform_directory"""

        mock_walk.return_value = self.example_directory_walk_vr_foraging
        job_in_dir_path = self.example_src
        overrides = dict()
        ffmpeg_arg_set = self.example_ffmpeg_args
        file_filter = None
        job_out_dir_path = Path("output_directory")
        expected_convert_video_args = [
            (
                Path("behavior-videos") / "FaceCamera" / "video.mp4",
                Path("output_directory") / "FaceCamera",
                self.example_ffmpeg_args,
            ),
            (
                Path("behavior-videos") / "FrontCamera" / "video.mp4",
                Path("output_directory") / "FrontCamera",
                self.example_ffmpeg_args,
            ),
            (
                Path("behavior-videos") / "SideCamera" / "video.mp4",
                Path("output_directory") / "SideCamera",
                self.example_ffmpeg_args,
            ),
        ]
        expected_symlink_args = [
            (
                Path("behavior-videos") / "FaceCamera" / "metadata.csv",
                Path("output_directory") / "FaceCamera" / "metadata.csv",
            ),
            (
                Path("behavior-videos") / "FrontCamera" / "metadata.csv",
                Path("output_directory") / "FrontCamera" / "metadata.csv",
            ),
            (
                Path("behavior-videos") / "SideCamera" / "metadata.csv",
                Path("output_directory") / "SideCamera" / "metadata.csv",
            ),
        ]
        actual_convert_video_args, actual_symlink_args = transform_directory(
            job_in_dir_path,
            job_out_dir_path,
            ffmpeg_arg_set,
            overrides,
            file_filter,
        )
        self.assertEqual(
            expected_convert_video_args, actual_convert_video_args
        )
        self.assertEqual(expected_symlink_args, actual_symlink_args)
        # Discovery must not touch the filesystem: every node of a
        # partitioned job runs it, so creating links here would have them
        # all racing to create the same ones.
        mock_symlink.assert_not_called()
        mock_mkdir.assert_has_calls(
            [
                call(parents=True, exist_ok=True),
                call(parents=True, exist_ok=True),
                call(parents=True, exist_ok=True),
            ]
        )

    @patch("aind_behavior_video_transformation.filesystem.walk")
    @patch("pathlib.Path.mkdir")
    @patch("aind_behavior_video_transformation.filesystem.symlink")
    def test_transform_directory_with_file_filter(
        self,
        mock_symlink: MagicMock,
        mock_mkdir: MagicMock,
        mock_walk: MagicMock,
    ):
        """Tests transform_directory with filter_filter set"""

        mock_walk.return_value = self.example_directory_walk_chronic_ephys
        job_in_dir_path = self.example_src
        overrides = dict()
        ffmpeg_arg_set = self.example_ffmpeg_args
        file_filter = ".*2025-05-13T20-00-00.*"
        job_out_dir_path = Path("output_directory")
        expected_convert_video_args = [
            (
                Path("behavior-videos")
                / "TopCamera"
                / "TopCamera_2025-05-13T20-00-00.mp4",
                Path("output_directory") / "TopCamera",
                self.example_ffmpeg_args,
            )
        ]
        expected_symlink_args = [
            (
                Path("behavior-videos")
                / "TopCamera"
                / "TopCamera_2025-05-13T20-00-00.csv",
                Path("output_directory")
                / "TopCamera"
                / "TopCamera_2025-05-13T20-00-00.csv",
            )
        ]
        actual_convert_video_args, actual_symlink_args = transform_directory(
            job_in_dir_path,
            job_out_dir_path,
            ffmpeg_arg_set,
            overrides,
            file_filter,
        )
        self.assertEqual(
            expected_convert_video_args, actual_convert_video_args
        )
        self.assertEqual(expected_symlink_args, actual_symlink_args)
        mock_symlink.assert_not_called()
        mock_mkdir.assert_has_calls([call(parents=True, exist_ok=True)])

    @staticmethod
    def _make_files(root: Path, relative_paths: list[str]):
        """Create empty files under root."""
        for relative_path in relative_paths:
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    @staticmethod
    def _selected(input_dir: Path, convert_video_args, symlink_args):
        """Paths, relative to input_dir, of the files a filter kept."""
        sources = [args[0] for args in convert_video_args] + [
            args[0] for args in symlink_args
        ]
        return sorted(p.relative_to(input_dir).as_posix() for p in sources)

    def test_transform_directory_with_file_filter_on_folders(self):
        """Tests file_filter selects files by their folder name, as in the
        file standard's {Camera}_{DateTime}/video.mkv streams, and that the
        date and time of a session folder above input_dir is ignored."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # The session folder above input_dir matches the filter too
            in_dir = Path(temp_dir) / "2025-05-13T20-00-00" / "behavior-videos"
            out_dir = Path(temp_dir) / "output_directory"
            streams = [
                "TopCamera_2025-05-13T19-00-00",
                "TopCamera_2025-05-13T20-00-00",
                "PortCamera_2025-05-13T20-00-00",
            ]
            self._make_files(
                in_dir,
                [f"{s}/video.mkv" for s in streams]
                + [f"{s}/metadata.csv" for s in streams],
            )

            convert_video_args, symlink_args = transform_directory(
                in_dir,
                out_dir,
                self.example_ffmpeg_args,
                dict(),
                "2025-05-13T20-00-00",
            )

        selected = [
            "PortCamera_2025-05-13T20-00-00",
            "TopCamera_2025-05-13T20-00-00",
        ]
        self.assertEqual(
            [
                (
                    in_dir / stream / "video.mkv",
                    out_dir / stream,
                    self.example_ffmpeg_args,
                )
                for stream in selected
            ],
            sorted(convert_video_args),
        )
        self.assertEqual(
            [
                (
                    in_dir / stream / "metadata.csv",
                    out_dir / stream / "metadata.csv",
                )
                for stream in selected
            ],
            sorted(symlink_args),
        )

    def test_file_filter_ignores_higher_level_folders(self):
        """Tests only the folder holding a file is searched: a date and time
        in a higher level folder inside input_dir, or in input_dir's own
        name, does not select the files below it."""
        with tempfile.TemporaryDirectory() as temp_dir:
            in_dir = Path(temp_dir) / "TopCamera_2025-05-13T20-00-00"
            self._make_files(
                in_dir,
                [
                    "video.mkv",
                    "2025-05-13T20-00-00/TopCamera_2025-05-13T19-00-00/"
                    "video.mkv",
                    "2025-05-13T20-00-00/TopCamera_2025-05-13T20-00-00/"
                    "video.mkv",
                ],
            )
            selected = self._selected(
                in_dir,
                *transform_directory(
                    in_dir,
                    Path(temp_dir) / "out",
                    self.example_ffmpeg_args,
                    dict(),
                    "2025-05-13T20-00-00",
                ),
            )
        self.assertEqual(
            ["2025-05-13T20-00-00/TopCamera_2025-05-13T20-00-00/" "video.mkv"],
            selected,
        )

    def test_file_filter_backwards_compatible(self):
        """Tests file_filter keeps the same files as before folder names
        were searched, for the legacy {Camera}/{Camera}_{DateTime}.mp4
        layout and for patterns written for file names."""
        files = [
            "TopCamera/TopCamera_2025-05-13T19-00-00.csv",
            "TopCamera/TopCamera_2025-05-13T19-00-00.mp4",
            "TopCamera/TopCamera_2025-05-13T20-00-00.csv",
            "TopCamera/TopCamera_2025-05-13T20-00-00.mp4",
            "FaceCamera/metadata.csv",
            "FaceCamera/video.mp4",
            "notes.txt",
        ]
        patterns = [
            "2025-05-13T20-00-00",
            ".*2025-05-13T20-00-00.*",
            r"\.csv$",
            r"^video\.mp4$",
            "^TopCamera_.*T19",
            "notes",
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            in_dir = Path(temp_dir) / "behavior-videos"
            self._make_files(in_dir, files)
            for pattern in patterns:
                with self.subTest(pattern=pattern):
                    # Before, only the file name was searched
                    expected = sorted(
                        f for f in files if re.search(pattern, Path(f).name)
                    )
                    selected = self._selected(
                        in_dir,
                        *transform_directory(
                            in_dir,
                            Path(temp_dir) / "out",
                            self.example_ffmpeg_args,
                            dict(),
                            pattern,
                        ),
                    )
                    self.assertEqual(expected, selected)

    def test_matches_file_filter(self):
        """Tests the pattern is searched for in the file name, then in the
        name of the folder holding it."""
        folder = "TopCamera_2025-05-13T20-00-00"
        self.assertTrue(
            matches_file_filter("2025-05-13T20-00-00", "video.mkv", folder)
        )
        self.assertTrue(
            matches_file_filter(r"^video\.mkv$", "video.mkv", folder)
        )
        self.assertTrue(
            matches_file_filter(
                "2025-05-13T20-00-00", "TopCamera_2025-05-13T20-00-00.mp4"
            )
        )
        self.assertFalse(
            matches_file_filter("2025-05-13T19-00-00", "video.mkv", folder)
        )
        self.assertFalse(
            matches_file_filter("2025-05-13T20-00-00", "video.mkv", None)
        )

    def test_create_symlinks(self):
        """Tests create_symlinks makes the requested links."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            src_path = temp_path / "metadata.csv"
            src_path.write_text("data")
            out_path = temp_path / "out" / "metadata.csv"

            create_symlinks([(src_path, out_path)])

            self.assertTrue(out_path.is_symlink())
            self.assertEqual("data", out_path.read_text())

    def test_create_symlinks_skips_existing(self):
        """Tests an existing destination is skipped, not an error.

        Reruns of a job, and dangling links left by an earlier run, must
        not abort the whole partition.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            src_path = temp_path / "metadata.csv"
            src_path.write_text("data")
            out_path = temp_path / "metadata_link.csv"

            create_symlinks([(src_path, out_path)])
            # Second call must be a no-op rather than FileExistsError
            create_symlinks([(src_path, out_path)])
            self.assertTrue(out_path.is_symlink())

            # A dangling link reads as absent to exists(), so it is
            # checked with is_symlink() first
            src_path.unlink()
            self.assertFalse(out_path.exists())
            create_symlinks([(src_path, out_path)])
            self.assertTrue(out_path.is_symlink())


if __name__ == "__main__":
    unittest.main()
