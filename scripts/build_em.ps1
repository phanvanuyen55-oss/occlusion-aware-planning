param([Parameter(Mandatory=$true)][string]$OsqpRoot, [string]$Generator = "Ninja")
$projectRoot = Split-Path -Parent $PSScriptRoot
cmake -S "$projectRoot/native/em" -B "$projectRoot/build/em" -G $Generator -DEM_BUILD_DEMO=OFF "-DEM_OSQP_ROOT=$OsqpRoot"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build "$projectRoot/build/em" --target online_em_worker_configurable
exit $LASTEXITCODE
