param(
    [string]$OutputPath = "ums-media-search-offline.zip"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$archive = Join-Path $projectRoot $OutputPath

if (Test-Path -LiteralPath $archive) {
    Remove-Item -LiteralPath $archive -Force
}

$tarArguments = @(
    "-a", "-c", "-f", $archive,
    "--exclude=$([IO.Path]::GetFileName($archive))",
    "--exclude=.git", "--exclude=.venv", "--exclude=.agents", "--exclude=smoke_media",
    "--exclude=cache", "--exclude=embeddings", "--exclude=frames",
    "--exclude=data/cache", "--exclude=data/embeddings", "--exclude=data/frames", "--exclude=data/ums.sqlite",
    "--exclude=__pycache__", "--exclude=*.pyc",
    "--exclude=entities.json", "--exclude=entities_by_file.json", "--exclude=entities_by_type.json",
    "--exclude=faces-log.txt", "--exclude=faces_by_cluster.json", "--exclude=faces_by_file.json", "--exclude=group_by_face.json",
    "--exclude=objects_by_file.json", "--exclude=objects_by_object.json", "--exclude=output.json",
    "--exclude=rag_answer.json", "--exclude=rag_evidence.json", "--exclude=results.json", "--exclude=search-log.txt", "--exclude=search_results.json", "--exclude=cars.json",
    "--exclude=package-build.log", "--exclude=package-build.err",
    "."
)

Push-Location $projectRoot
try {
    & tar.exe @tarArguments
    if ($LASTEXITCODE -ne 0) { throw "tar.exe failed with exit code $LASTEXITCODE" }
    $sizeGb = [math]::Round((Get-Item -LiteralPath $archive).Length / 1GB, 2)
    Write-Output "Created $archive ($sizeGb GB)"
}
finally {
    Pop-Location
}
