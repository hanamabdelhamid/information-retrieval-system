from pathlib import Path
import shutil

def save_single_csv(dataframe, file_path):
    """
    Save a Spark DataFrame as one CSV file with headers.
    """

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_dir = file_path.parent / f"_{file_path.stem}_temp"

    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    try:
        dataframe.coalesce(1).write \
            .mode("overwrite") \
            .option("header", "true") \
            .option("encoding", "UTF-8") \
            .csv(str(temp_dir))

        part_files = list(temp_dir.glob("part-*.csv"))

        if not part_files:
            raise RuntimeError(
                f"CSV file was not generated: {file_path}"
            )

        if file_path.exists():
            file_path.unlink()

        shutil.move(
            str(part_files[0]),
            str(file_path)
        )

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
