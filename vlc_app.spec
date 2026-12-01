# PyInstaller build recipe for the VLC STAR-RIS desktop app.
# Build with:  pyinstaller vlc_app.spec --noconfirm
# Output:      dist/VLC_STAR_RIS/VLC_STAR_RIS(.exe)

import sys

a = Analysis(
    ['app.py'],
    pathex=['.'],
    datas=[('assets/app.png', 'assets'), ('assets/app.ico', 'assets')],
    # matplotlib picks savefig backends at runtime, so PyInstaller can't see them
    hiddenimports=['run_integration_test', 'generate_plots', 'PIL.ImageTk',
                   'matplotlib.backends.backend_agg', 'matplotlib.backends.backend_pdf'],
    excludes=['IPython', 'jupyter', 'notebook', 'pytest', 'torch.utils.tensorboard',
              'tensorboard', 'torchvision', 'torchaudio'],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VLC_STAR_RIS',
    console=False,
    icon='assets/app.ico' if sys.platform.startswith('win') else None,
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name='VLC_STAR_RIS', upx=False)
