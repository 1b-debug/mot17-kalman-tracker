"""Download MOT17 labels and corresponding official sequence videos."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile


SEQUENCES = ('MOT17-05-FRCNN', 'MOT17-09-FRCNN')
SOURCE = 'https://motchallenge.net'


def download(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix('.part')
    with urlopen(url, timeout=60) as reply, temporary.open('wb') as stream:
        copyfileobj(reply, stream)
    temporary.replace(destination)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--labels-only', action='store_true')
    parser.add_argument('--sequences', nargs='+', default=SEQUENCES)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    labels = args.data / 'MOT17Labels.zip'
    download(f'{SOURCE}/data/{labels.name}', labels)
    with ZipFile(labels) as archive:
        for sequence in args.sequences:
            for item in ('seqinfo.ini', 'det/det.txt', 'gt/gt.txt'):
                member = f'train/{sequence}/{item}'
                target = args.data / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
    if not args.labels_only:
        for sequence in args.sequences:
            name = f'{sequence}-raw.mp4'
            download(f'{SOURCE}/sequenceVideos/{name}', args.data / name)


if __name__ == '__main__':
    main()
