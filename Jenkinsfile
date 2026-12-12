// FeatureOps CI: declarative Jenkins pipeline.
//
// Status: written, NOT yet executed on a Jenkins controller, and not run on
// Linux. The required stages and the bench/docs stages pass locally through
// scripts/ci.py on Windows; services and airflow report SKIP (no adapter
// yet) and image was not run (no Docker daemon). See docs/deployment.md.
//
// Every stage runs `scripts/ci.py --stage <name>`, the same code local CI
// runs, so the two cannot drift (tests/unit/test_ci_script.py checks that
// each stage named here exists in scripts/ci.py).
//
// Agent requirements: git, uv (https://docs.astral.sh/uv/), and network
// access to PyPI for the first `uv sync` (later builds use the uv cache).
// Docker only when BUILD_IMAGE is set. Setup: docs/deployment.md.
//
// Security: PR builds never receive credentials. The only credential, an API
// token for the container smoke test, is bound only when BUILD_IMAGE is set
// and the build is not a change request. In a multibranch job, also limit
// "Trust" for fork pull requests so a fork cannot change this file.

def ci(String stage) {
    // `stage` is always one of the literal names below, never user input.
    if (isUnix()) {
        sh "uv run --frozen python scripts/ci.py --stage ${stage}"
    } else {
        bat "uv run --frozen python scripts/ci.py --stage ${stage}"
    }
}

pipeline {
    // Pin a label for a CPU agent with uv installed, e.g. agent { label 'linux-cpu' }.
    agent any

    options {
        disableConcurrentBuilds()
        timeout(time: 90, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '30', artifactNumToKeepStr: '10'))
    }

    parameters {
        booleanParam(name: 'RUN_SERVICE_TESTS', defaultValue: false,
            description: 'Service-profile adapter tests. No adapter exists yet (Redis/MLflow are roadmap), so this reports SKIP.')
        booleanParam(name: 'RUN_AIRFLOW_TESTS', defaultValue: false,
            description: 'Airflow DAG tests. The Airflow adapter is roadmap, so this reports SKIP.')
        booleanParam(name: 'RUN_BENCHMARKS', defaultValue: false,
            description: 'Small synthetic benchmark profile (about 3 minutes on a laptop CPU). Results archived under reports/bench.')
        booleanParam(name: 'BUILD_IMAGE', defaultValue: false,
            description: 'Build the Docker image and smoke-test the API container. Needs Docker on the agent.')
        booleanParam(name: 'RENDER_DOCS', defaultValue: false,
            description: 'Check relative links in README/docs and the asset manifest.')
    }

    environment {
        // No UV_FROZEN here: it turns `uv lock --check` into a validity-only check.
        // ci() passes --frozen itself.
        UV_NO_PROGRESS = '1'
        PYTHONUNBUFFERED = '1'
        // Keep native thread pools small on shared agents (configs/ci.yaml caps DuckDB too).
        OMP_NUM_THREADS = '2'
        OPENBLAS_NUM_THREADS = '2'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                dir('reports') { deleteDir() }
            }
        }
        stage('Toolchain and locked dependencies') {
            steps { ci('toolchain') }
        }
        stage('Ruff format') {
            steps { ci('format') }
        }
        stage('Ruff check') {
            steps { ci('lint') }
        }
        stage('mypy') {
            steps { ci('typecheck') }
        }
        stage('Unit, property, oracle and security tests') {
            steps { ci('tests-core') }
        }
        stage('Integration and recovery tests') {
            steps { ci('tests-integration') }
        }
        stage('End-to-end CPU demo') {
            steps { ci('demo') }
        }
        stage('Leakage, parity and release gates') {
            steps { ci('gates') }
        }
        stage('Packaging smoke test') {
            steps { ci('package') }
        }
        stage('Secret and dependency scan') {
            steps { ci('scan') }
        }
        stage('Service adapter tests') {
            when { expression { params.RUN_SERVICE_TESTS } }
            steps { ci('services') }
        }
        stage('Airflow DAG tests') {
            when { expression { params.RUN_AIRFLOW_TESTS } }
            steps { ci('airflow') }
        }
        stage('Small benchmark') {
            when { expression { params.RUN_BENCHMARKS } }
            steps { ci('bench') }
        }
        stage('Docker image') {
            when {
                allOf {
                    expression { params.BUILD_IMAGE }
                    not { changeRequest() }
                }
            }
            steps {
                withCredentials([string(credentialsId: 'featureops-api-token', variable: 'FEATUREOPS_API_TOKEN')]) {
                    ci('image')
                }
            }
        }
        stage('Docs') {
            when { expression { params.RENDER_DOCS } }
            steps { ci('docs') }
        }
    }

    post {
        always {
            junit allowEmptyResults: true, testResults: 'reports/junit/*.xml'
            archiveArtifacts allowEmptyArchive: true,
                artifacts: 'reports/*.json, reports/*.txt, reports/bench/**/*.json, reports/bench/**/*.csv, reports/bench/**/*.md, reports/bench/**/*.svg'
        }
    }
}
