[CmdletBinding(DefaultParameterSetName = 'Batch')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$UpdatedBank,
    [Parameter(ParameterSetName = 'Batch')][string]$SealedUpdatedBank,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$AsOfUtc,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Batch,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Checkout,
    [Parameter(Mandatory, ParameterSetName = 'Plan')][string]$PlanFile,
    [string]$PlansDir = 'E:\priced-in-pc\pilot_plans',
    [ValidateRange(1, 40)][int]$MaxOpusRuns = 40,
    [ValidateRange(1, 100)][double]$NewsCapGb = 10,
    [switch]$DryRun
)
# Mid-week update batch (-PlanFile auto = today's midweek-YYYYMMDD.json): the update banks come from pilot_asof.ps1 -Midweek (bank/update.py: per-arm b\ and g0\).
$ErrorActionPreference = 'Stop'
$day = Join-Path $PSScriptRoot 'pilot_day.ps1'
if ($PlanFile) {
    & $day -PlanFile $PlanFile -PlansDir $PlansDir -NewsCapGb $NewsCapGb -DryRun:$DryRun -Midweek
} else {
    $extra = @{}
    if ($SealedUpdatedBank) { $extra['SealedBank'] = $SealedUpdatedBank }
    & $day -Bank $UpdatedBank -AsOfUtc $AsOfUtc -Batch $Batch -Checkout $Checkout `
        -MaxOpusRuns $MaxOpusRuns -NewsCapGb $NewsCapGb -DryRun:$DryRun -Midweek @extra
}
