@echo off
rem Prepare Google Scanned Objects and ABC models and generate a floor-drop
rem dataset from them, in one run:
rem   1. Download and prepare GSO_COUNT Google Scanned Objects.
rem   2. Download the archives of ABC chunk ABC_CHUNK (several GB).
rem   3. Prepare ABC_COUNT ABC models of that chunk.
rem   4. Sample a floor-drop worker config from the prepared models.
rem   5. Generate the dataset of that config.
rem
rem The run stops at the first step that fails. Every step can be run again:
rem prepared models and downloaded archives are skipped. Requires the
rem telekinesis-illusion conda environment with the abc extra installed:
rem   python -m pip install "telekinesis-illusion[abc]"
rem Paths are relative to the current directory, where the dataset is written
rem to output/.

setlocal

rem --- Settings ---
set ROOT=E:/assets
set GSO_COUNT=20
set ABC_CHUNK=14
set ABC_COUNT=20
set CONFIG=floor_drop.yaml

call conda activate telekinesis-illusion || exit /b 1

echo [1/5] Preparing %GSO_COUNT% Google Scanned Objects in %ROOT%
python -m telekinesis.illusion.scripts.prepare_gso_assets --root %ROOT% --page 1 --page-size %GSO_COUNT% || exit /b 1

echo [2/5] Downloading ABC chunk %ABC_CHUNK%
python -m telekinesis.illusion.scripts.prepare_abc_assets download --chunk %ABC_CHUNK% --root %ROOT% || exit /b 1

echo [3/5] Preparing %ABC_COUNT% ABC models of chunk %ABC_CHUNK%
python -m telekinesis.illusion.scripts.prepare_abc_assets prepare --chunk %ABC_CHUNK% --root %ROOT% --max-models %ABC_COUNT% || exit /b 1

echo [4/5] Sampling the worker config %CONFIG%
python -m telekinesis.illusion.scripts.sample_floor_drop_config --root %ROOT% --output %CONFIG% || exit /b 1

echo [5/5] Generating the dataset of %CONFIG%
python -m telekinesis.illusion.examples.generate_synthetic_data_with_bin_picking_worker --config-file %CONFIG% --no-preview || exit /b 1
