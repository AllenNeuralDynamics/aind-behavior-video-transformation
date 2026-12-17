"""Module that defines the ETL class for behavior video transformations."""

import logging
import os
import shlex
import sys
from pathlib import Path
from subprocess import CalledProcessError
from time import time

from aind_data_transformation.core import (
    BasicJobSettings,
    GenericEtl,
    JobResponse,
    get_parser,
)
from pydantic import Field, model_validator

from aind_behavior_video_transformation.filesystem import (
    build_overrides_dict,
    create_symlinks,
    transform_directory,
)
from aind_behavior_video_transformation.transform_videos import (
    CompressionRequest,
    Encoding,
    convert_video,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


# What convert_video raises for a video it could not convert, as opposed to
# a bug: ffmpeg failing, dropped frames, or a metadata.csv unfit for the
# preview metadata.
_CONVERSION_ERRORS = (
    CalledProcessError,
    FileNotFoundError,
    RuntimeError,
    ValueError,
)


def _format_conversion_error(video_path: Path, exc: Exception) -> str:
    """Format a conversion failure as a single log record body.

    The format keeps each piece of an ffmpeg failure on its own line so its
    stderr is clearly visible to readers and to log aggregators.
    """
    if not isinstance(exc, CalledProcessError):
        return f"Conversion failed for {video_path}\n{exc}"
    stderr = exc.stderr or "(no stderr captured)"
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    stderr = stderr.rstrip("\n")
    return (
        f"FFmpeg conversion failed for {video_path}\n"
        f"Command: {shlex.join(exc.cmd)}\n"
        f"Return code: {exc.returncode}\n"
        f"--- ffmpeg stderr ---\n"
        f"{stderr}\n"
        f"--- end stderr ---"
    )


class BehaviorVideoJobSettings(BasicJobSettings):
    """
    BehaviorJob settings. Inherits both fields input_source and
    output_directory from BasicJobSettings.
    """

    compression_requested: CompressionRequest = Field(
        default=CompressionRequest(),
        description="Compression requested for video files",
    )
    video_specific_compression_requests: (
        list[tuple[Path | str, CompressionRequest]] | None
    ) = Field(
        default=None,
        description=(
            "Pairs of video files or directories containing videos, and "
            "compression requests that differ from the global compression "
            "request"
        ),
    )

    ffmpeg_thread_cnt: int = Field(
        default=0,
        description=(
            "Threads for each of ffmpeg's decoder, filters and encoders; 0 "
            "lets ffmpeg choose."
        ),
    )
    write_previews: bool = Field(
        default=True,
        description=(
            "Also write a preview video, its preview metadata, and a poster "
            "image beside each video compressed with a preset. Turning it "
            "off also skips the checks on metadata.csv, so data that cannot "
            "meet them can still be uploaded."
        ),
    )
    file_filter: str | None = Field(
        default=None,
        description=(
            "If set, keep only files whose name, or the name of the folder "
            "holding them, matches this regex pattern (re.search). Higher "
            "level folders are not searched."
        ),
    )

    parallel_compression: bool | None = Field(
        default=None,
        description=(
            "Deprecated and ignored. Parallelism now comes from running one "
            "task per partition; set num_partitions and partition_number "
            "instead. This field will be removed in a future release."
        ),
    )

    partition_number: int = Field(
        default=1,
        ge=1,
        description=(
            "1-based partition index for this node. Pass "
            "$SLURM_ARRAY_TASK_ID here with --array=1-N (NOT 0-based)."
        ),
    )

    num_partitions: int = Field(
        default=1,
        ge=1,
        description=(
            "Total number of partitions in the array. Must be identical on "
            "every node. Default 1 means this node processes all videos."
        ),
    )

    @model_validator(mode="after")
    def _check_partition_in_range(self) -> "BehaviorVideoJobSettings":
        """Ensure partition_number does not exceed num_partitions."""
        if self.partition_number > self.num_partitions:
            raise ValueError(
                f"partition_number ({self.partition_number}) exceeds "
                f"num_partitions ({self.num_partitions})"
            )
        return self


class BehaviorVideoJob(GenericEtl[BehaviorVideoJobSettings]):
    """
    Main class to handle behavior video transformations.

    This class is responsible for running the compression job on behavior
    videos.  It processes the input videos based on the provided settings and
    generates the transformed videos in the specified output directory.

    Attributes
    ----------
    job_settings : BehaviorVideoJobSettings
        Settings specific to the behavior video job, including input source,
        output directory, and compression requests.

    Methods
    -------
    run_job() -> JobResponse
    """

    def _run_serial(
        self,
        convert_video_args: list[tuple[Path, Path, Encoding]],
    ) -> list[tuple[Path, Exception]]:
        """Run conversions one at a time, collecting failures."""
        errors: list[tuple[Path, Exception]] = []
        thread_cnt = self.job_settings.ffmpeg_thread_cnt
        write_previews = self.job_settings.write_previews
        for params in convert_video_args:
            video_path = params[0]
            try:
                result = convert_video(*params, thread_cnt, write_previews)
            except _CONVERSION_ERRORS as exc:
                errors.append((video_path, exc))
            else:
                logger.info("FFmpeg job completed: %s", result)
        return errors

    def _run_compression(
        self,
        convert_video_args: list[tuple[Path, Path, Encoding]],
    ) -> None:
        """
        Runs CompressionRequests at the specified paths, sequentially within
        this partition.
        """
        errors = self._run_serial(convert_video_args)

        if not errors:
            return

        formatted = [
            _format_conversion_error(video_path, exc)
            for video_path, exc in errors
        ]
        for block in formatted:
            logger.error(block)
        raise RuntimeError(
            f"{len(errors)} conversion(s) failed:\n\n" + "\n\n".join(formatted)
        )

    @staticmethod
    def _partition_args(items: list, num_partitions: int) -> list[list]:
        """Spread a list of work items round-robin across partitions.

        Used for the videos and for the symlinks separately, so that each
        partition receives a comparable count of each kind. Handling them
        separately keeps the expensive transcode work evenly distributed
        rather than letting the directory layout pile every video onto one
        partition.

        Assignment depends only on the sorted input paths, so every node in
        the array derives the same split independently, without
        coordinating.

        Returns one list per partition, in partition order.
        """
        partitions: list[list] = [[] for _ in range(num_partitions)]
        for index, params in enumerate(
            sorted(items, key=lambda params: str(params[0]))
        ):
            partitions[index % num_partitions].append(params)
        return partitions

    def run_job(self) -> JobResponse:
        """
        Main public method to run the compression job.

        Run the compression job for behavior videos.

        This method processes the input videos based on the provided settings,
        applies the necessary compression transformations, and saves the output
        videos to the specified directory. It also handles any specific
        compression requests for individual videos or directories.

        Returns
        -------
        JobResponse
            Contains the status code, a message indicating the job duration,
            and any additional data.
        """
        job_start_time = time()

        video_comp_pairs = (
            self.job_settings.video_specific_compression_requests
        )
        job_out_dir_path = self.job_settings.output_directory.resolve()
        Path(job_out_dir_path).mkdir(parents=True, exist_ok=True)
        job_in_dir_path = self.job_settings.input_source.resolve()
        overrides = build_overrides_dict(video_comp_pairs, job_in_dir_path)

        encoding = self.job_settings.compression_requested.determine_encoding()
        file_filter = self.job_settings.file_filter
        convert_video_args, symlink_args = transform_directory(
            job_in_dir_path,
            job_out_dir_path,
            encoding,
            overrides,
            file_filter,
        )

        total_videos = len(convert_video_args)
        total_symlinks = len(symlink_args)
        partition_number = self.job_settings.partition_number
        num_partitions = self.job_settings.num_partitions

        # This script runs once per SLURM array task; every task executes
        # this same code independently with a different partition_number
        # (from $SLURM_ARRAY_TASK_ID). _partition_args deterministically
        # computes the full split into num_partitions groups, and each task
        # selects only the group it is responsible for. The split is derived
        # identically on every node, so no coordination is needed.
        #
        # Videos and symlinks are split separately so each node gets a
        # comparable share of both. Creating the symlinks here rather than
        # during discovery is what stops every node from racing to create
        # the same links.
        this_partition = self._partition_args(
            convert_video_args, num_partitions
        )[partition_number - 1]
        these_symlinks = self._partition_args(
            symlink_args, num_partitions
        )[partition_number - 1]

        logger.info(
            "Partition %d/%d: %d of %d videos, %d of %d symlinks",
            partition_number,
            num_partitions,
            len(this_partition),
            total_videos,
            len(these_symlinks),
            total_symlinks,
        )

        create_symlinks(these_symlinks)
        self._run_compression(this_partition)

        job_end_time = time()
        return JobResponse(
            status_code=200,
            message=f"Job finished in: {job_end_time-job_start_time}",
            data=None,
        )


if __name__ == "__main__":
    sys_args = sys.argv[1:]
    parser = get_parser()
    cli_args = parser.parse_args(sys_args)
    if cli_args.job_settings is not None:
        job_settings = BehaviorVideoJobSettings.model_validate_json(
            cli_args.job_settings
        )
    elif cli_args.config_file is not None:
        job_settings = BehaviorVideoJobSettings.from_config_file(
            cli_args.config_file
        )
    else:
        job_settings = BehaviorVideoJobSettings(
            input_source=Path("tests/test_video_in_dir"),
            output_directory=Path("tests/test_video_out_dir"),
        )

    job = BehaviorVideoJob(job_settings=job_settings)

    job_response = job.run_job()
    print(job_response.status_code)

    logger.info(job_response.model_dump_json())
