"""Include portable configuration and stage helpers in built wheels."""
from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithAssets(build_py):
    def run(self):
        super().run()
        root=Path(__file__).resolve().parent
        destination=Path(self.build_lib)/'fedgfm_privacy/_assets'
        for folder in ('configs','scripts','runtime'):
            for source in (root/folder).rglob('*'):
                if not source.is_file() or '__pycache__' in source.parts or source.suffix=='.pyc':continue
                target=destination/source.relative_to(root)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)


setup(cmdclass={'build_py':BuildWithAssets})
