"""Unpack the result files of single runs (kept as zip files so that the repository stays small). Run once after download:
    python unpack_results.py
The policies after learning are not needed for most checks. If policies_step4.zip, policies_step5.zip or policies_step6.zip
from the release page lie in this folder, they are unpacked too."""
import glob, os, zipfile


def main():
    for z in sorted(glob.glob("step*/runs.zip") + glob.glob("step*/retest.zip")):
        zipfile.ZipFile(z).extractall(os.path.dirname(z)); print("unpacked", z)
    for z in sorted(glob.glob("policies_step*.zip")):
        zipfile.ZipFile(z).extractall("."); print("unpacked", z)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__))); main()
