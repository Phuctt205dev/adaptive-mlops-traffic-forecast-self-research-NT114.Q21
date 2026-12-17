param(
    [Parameter(Mandatory = $true)]
    [string]$AwsAccountId,

    [string]$AwsRegion = "ap-southeast-1",

    [string]$RepositoryPrefix = "traffic-mlops",

    # Immutable tag: defaults to the current commit. Never reuse a tag for new
    # content (ECR repositories can enforce this with image_tag_mutability = IMMUTABLE).
    [string]$Tag = "",

    # Also move the mutable `latest` tag. Fails on IMMUTABLE repositories.
    [switch]$PushLatest,

    [string]$FrontendApiBaseUrl = "https://api.example.com/api/v1",

    [string]$FrontendBasePath = "/"
)

$ErrorActionPreference = "Stop"

if (-not $Tag) {
    $Tag = (git rev-parse --short=12 HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $Tag) { throw "Cannot read the git commit; pass -Tag explicitly." }
    if (git status --porcelain) { Write-Warning "Working tree has uncommitted changes; tag $Tag will not match its commit exactly." }
}
if ($Tag -eq "latest") { throw "Use an immutable tag (for example the git commit), not latest." }

$registry = "$AwsAccountId.dkr.ecr.$AwsRegion.amazonaws.com"
$images = @(
    @{
        Name = "traffic-api"
        Repository = "$RepositoryPrefix/traffic-api"
        Dockerfile = "infra/backend/Dockerfile"
        Context = "."
        BuildArgs = @()
    },
    @{
        Name = "traffic-airflow"
        Repository = "$RepositoryPrefix/traffic-airflow"
        Dockerfile = "infra/airflow/Dockerfile"
        Context = "."
        BuildArgs = @()
    },
    @{
        Name = "traffic-mlflow"
        Repository = "$RepositoryPrefix/traffic-mlflow"
        Dockerfile = "infra/mlflow/Dockerfile"
        Context = "."
        BuildArgs = @()
    },
    @{
        Name = "traffic-web"
        Repository = "$RepositoryPrefix/traffic-web"
        Dockerfile = "frontend/Dockerfile.prod"
        Context = "frontend"
        BuildArgs = @(
            "--build-arg", "VITE_API_BASE_URL=$FrontendApiBaseUrl",
            "--build-arg", "VITE_BASE_PATH=$FrontendBasePath"
        )
    }
)

Write-Host "Logging in to ECR registry $registry"
aws ecr get-login-password --region $AwsRegion |
    docker login --username AWS --password-stdin $registry

foreach ($image in $images) {
    $remoteImage = "$registry/$($image.Repository):$Tag"
    $latestImage = "$registry/$($image.Repository):latest"
    $buildArgs = @(
        "build",
        "-f", $image.Dockerfile,
        "-t", $remoteImage,
        "--label", "org.opencontainers.image.revision=$Tag"
    ) + $image.BuildArgs + @($image.Context)

    Write-Host "Building $($image.Name) -> $remoteImage"
    docker @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "docker build failed for $($image.Name)" }

    Write-Host "Pushing $remoteImage"
    docker push $remoteImage
    if ($LASTEXITCODE -ne 0) { throw "docker push failed for $remoteImage" }
    if ($PushLatest) {
        docker tag $remoteImage $latestImage
        docker push $latestImage
    }
}

Write-Host "Done. Image tag: $Tag"
