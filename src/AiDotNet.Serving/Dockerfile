# syntax=docker/dockerfile:1

FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src

# Copy solution/project metadata first for optimal layer caching
COPY Directory.Packages.props global.json ./
COPY src/Directory.Build.props src/
COPY src/AiDotNet.csproj src/
COPY src/AiDotNet.Generators/AiDotNet.Generators.csproj src/AiDotNet.Generators/
COPY src/AiDotNet.Resources/AiDotNet.Resources.csproj src/AiDotNet.Resources/
COPY src/AiDotNet.Serving/AiDotNet.Serving.csproj src/AiDotNet.Serving/
COPY src/AiDotNet.CodeAnalysis.TreeSitter/AiDotNet.CodeAnalysis.TreeSitter.csproj src/AiDotNet.CodeAnalysis.TreeSitter/

RUN dotnet restore src/AiDotNet.Serving/AiDotNet.Serving.csproj

# Copy full source and publish Release build
COPY src/ src/
RUN dotnet publish src/AiDotNet.Serving/AiDotNet.Serving.csproj \
    -c Release \
    -o /app/publish \
    --no-restore

FROM mcr.microsoft.com/dotnet/aspnet:10.0 AS runtime
WORKDIR /app

# Install curl for container HEALTHCHECK and create a dedicated non-root user
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/models \
    && chown -R appuser:appuser /app

COPY --from=build --chown=appuser:appuser /app/publish ./

USER appuser

ENV ASPNETCORE_URLS=http://+:8080 \
    DOTNET_EnableDiagnostics=0

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail --silent http://localhost:8080/health || exit 1

ENTRYPOINT ["dotnet", "AiDotNet.Serving.dll"]
