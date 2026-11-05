param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$MergeArgs
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..\..")

Set-Location $RepoRoot

python3 CinterServer/cinter/craftmaster/craftmaster_bedrock_extract.py
python3 CinterServer/cinter/craftmaster/craftmaster_bedrock_build.py
python3 CinterServer/cinter/craftmaster/craftmaster_bedrock_merge.py --sync-bedrock-states @MergeArgs
