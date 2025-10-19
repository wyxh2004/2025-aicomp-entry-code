# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

# 添加数据文件
added_files = [
    ('datasets/NASA/*.mat', 'datasets/NASA'),  # NASA数据集
    ('target', 'target'),  # 输出目录
]

a = Analysis(
    ['run_battery_prediction.py'],
    pathex=[],
    binaries=[],
    datas=added_files,
    hiddenimports=[
        'numpy', 
        'scipy.io', 
        'torch', 
        'torch.nn', 
        'torch.nn.functional', 
        'sklearn.metrics',
        'pandas',
        'matplotlib',
        'matplotlib.pyplot',
        'matplotlib.patches',
        'matplotlib.lines',
        'pylab',
        'sklearn.metrics.pairwise',
        'torch.utils.data',
        'torch.optim',
        'torch.cuda',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# 排除一些不必要的大型模块以减小最终文件大小
a.binaries = [x for x in a.binaries if not x[0].startswith('torch/include')]
a.binaries = [x for x in a.binaries if not x[0].startswith('torch/lib/')]
a.binaries = [x for x in a.binaries if not x[0].startswith('torch/share/')]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='BatteryCapacityPredictionTool',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='NONE',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='BatteryCapacityPredictionTool',
)