#!/usr/bin/env nextflow
// SPDX-License-Identifier: GPL-3.0-or-later
// A thin Nextflow wrapper around RunLab: run + validate each lab as a process,
// so a lab drops into existing Nextflow pipelines.
//
// Usage (from the repo root, with runlab on PATH):
//   nextflow run integrations/main.nf
//   nextflow run integrations/main.nf --labs repressilator-ode,solubility-onnx

nextflow.enable.dsl = 2

params.labs = "repressilator-ode,repressilator-stochastic,solubility-onnx,indra-pysb-mechanism"

process RUNLAB {
    tag "${lab}"
    publishDir "results", mode: 'copy'

    input:
    val lab

    output:
    path "out/${lab}", emit: outputs

    script:
    """
    runlab run ${lab} --out out
    runlab validate ${lab}
    """
}

workflow {
    Channel.fromList(params.labs.tokenize(',')) | RUNLAB
}
