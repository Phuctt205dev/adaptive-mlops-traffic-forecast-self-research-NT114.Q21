param(
    [Parameter(Mandatory = $true)]
    [string]$AwsAccountId,

    [string]$AwsRegion = "ap-southeast-1",

    [string]$RepositoryPrefix = "traffic-mlops",

    # Tag pushed by build_and_push_ecr.ps1 (default: the current git commit).
    [string]$ImageTag = "",

    [string]$ApiBaseUrl = "https://api.example.com/api/v1",

    [string]$FrontendOrigin = "https://phuctt205dev.github.io",

    [string]$OutputPath = ""
)

$ErrorActionPreference = "Stop"

if (-not $ImageTag) {
    $ImageTag = (git rev-parse --short=12 HEAD).Trim()
}
if ($ImageTag -eq "latest") { throw "Render an immutable image tag, not latest." }
if (-not (Test-Path "k8s/overlays/eks/secrets.env")) {
    throw "Create k8s/overlays/eks/secrets.env from secrets.env.example first (it is git-ignored)."
}

$registry = "$AwsAccountId.dkr.ecr.$AwsRegion.amazonaws.com"
$manifest = (kubectl kustomize k8s/overlays/eks) -join "`n"
if ($LASTEXITCODE -ne 0) { throw "kubectl kustomize failed" }

$manifest = $manifest.Replace("000000000000.dkr.ecr.ap-southeast-1.amazonaws.com/traffic-mlops", "$registry/$RepositoryPrefix")
$manifest = $manifest.Replace(":git-sha", ":$ImageTag")
$manifest = $manifest.Replace("https://api.example.com/api/v1", $ApiBaseUrl)
$manifest = $manifest.Replace("https://phuctt205dev.github.io", $FrontendOrigin)

if ($OutputPath) {
    $directory = Split-Path -Parent $OutputPath
    if ($directory) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }
    Set-Content -Path $OutputPath -Value $manifest -Encoding utf8
    Write-Host "Rendered EKS manifest: $OutputPath"
} else {
    $manifest
}
