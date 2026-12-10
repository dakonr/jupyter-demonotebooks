# Computation used to train notable AI models - Data package

This data package contains the data that powers the chart ["Computation used to train notable AI models"](https://ourworldindata.org/grapher/notable-ai-models?v=1&csvType=full&useColumnShortNames=false&metric=compute&color=reporting) on the Our World in Data website.

### Active Filters

A filtered subset of the full data was downloaded. The following filters were applied:

## CSV structure

Each row is an observation for an entity (usually a country or region) at a timepoint.

- "Entity" — the name of the entity, e.g. "United States".
- "Code" — our internal entity code. For most countries this is the [ISO alpha-3](https://en.wikipedia.org/wiki/ISO_3166-1_alpha-3) code, e.g. "USA"; historical and other non-standard entities get a custom code.
- "Year" or "Day" — the timepoint. Annual data has a "Year" column holding an integer year; otherwise a "Day" column holds a date string in the form "YYYY-MM-DD".
- Every remaining column is a data column, each one a time series. Downloaded with the "full data" option each corresponds to one time series below; with "only selected data visible in the chart" they are transformed depending on the chart type, so the correspondence may be less direct.


## Metadata.json structure

The .metadata.json file contains metadata about the data package. The "charts" key contains information to recreate the chart, like the title, subtitle etc. The "columns" key contains information about each of the columns in the csv, like the unit, timespan covered, citation for the data etc.

## How we process data at Our World in Data

Our World in Data is almost never the original producer of the data - almost all of the data we use has been compiled by others. If you want to re-use data, it is your responsibility to ensure that you adhere to the sources' license and to credit them correctly. Please note that a single time series may have more than one source - e.g. when we stitch together data from different time periods by different producers or when we calculate per capita metrics using population data from a second source.

Preparing this data involves several processing steps. Depending on the data, this can include standardizing country names and world region definitions, converting units, calculating derived indicators such as per capita measures, as well as adding or adapting metadata such as the name or the description given to an indicator.
[Read about our data pipeline](https://docs.owid.io/projects/etl/).

## Detailed information about each time series


### Training computation
Total number of floating-point operations used to train an AI model.
Last updated: March 12, 2025  
Next expected update: January 2027  
Unit: FLOP  
Source: Epoch AI (2026) – with major processing by Our World in Data  

#### How to cite this data

Epoch AI (2026) – with major processing by Our World in Data

#### How this data is described by its producers
Quantity of compute used to train the model, in FLOP. This is the total training compute for a given model, i.e. pretrain + finetune. It should be filled in here when directly reported, or calculated via GPU-hours or backpropagation gradient updates.

Compute is measured in units of floating point operations (FLOP). For older models, sometimes the relevant operations were integer operations - in this case we report these instead. We do not apply any multiplier to adjust for operations potentially being more valuable under different tensor formats or precisions, for example FP16 versus FP32 or BF16. Some sources report compute in multiplications-and-addition operations, fused multiply-adds (FMAs), or similar. We treat one multadd/FMA as being equivalent to two FLOP to match typical reporting of chip performance.

In the simplest case, training compute is directly reported in a paper, and we enter this figure into the database. When compute is not reported, we use two main methods to estimate it: hardware details and usage, and counting the operations based on model architecture and data. When there is enough information to count the operations, this is preferred in our dataset, because typically hardware-based estimates require assumptions about utilization, which may reduce the estimates’ accuracy.

When details about model architecture, training data, hardware, and development time are scarce, it may be informative to compare the model’s performance on benchmarks to that of other models.

The confidence statuses specify the following bounds as 90% confidence intervals:

- Confident - ±3x (~0.5 orders of magnitude).
- Likely - ±10x (1 order of magnitude).
- Speculative - ±31x (~1.5 orders of magnitude).

Confidence applies to the recorded values for Training compute, Parameters, and Training dataset size. It describes confidence for the most uncertain of these values, for the ones that have a non-empty entry.

**Confident:** This is based on primary or reliable sources who are providing specific technical details that allow us to make this estimate using a methodology we are confident is correct. If a lab discloses in a technical paper that a model was trained on 30,000 H100s for 45 days, we would make a confident estimate.

**Likely:** Similar to confident in terms of methodology, but the inputs to the methodology are not as reliable. For instance, we might base an estimate of how many GPUs were used for a training run on a detailed leak, a less reliable source (ie, what an engineer discusses on a podcast), the size of a datacenter we are tracking, or a vague but trustworthy source.

**Speculative:** Our best guess, based on methodologies or sources we think are informative but don’t have confidence in. For instance, we might base an estimate on the compute used to train other models with similar capabilities. Speculative estimates may change substantially as more information comes to light.


### Source of training compute
Whether the developer of an AI model reported how much computation was used to train it, or Epoch AI estimated it.
Last updated: March 12, 2025  
Next expected update: January 2027  
Source: Epoch AI (2026) – with major processing by Our World in Data  

#### How to cite this data

Epoch AI (2026) – with major processing by Our World in Data

#### How this data is described by its producers
Indicates how the quantity of training compute was found or estimated. Options include: "Reported", when the developers report how much training compute was used. "Operation counting", when the parameters, training data, and/or architecture are known, and these are used to estimate the number of operations performed while training. "Hardware", when the training time and/or hardware type are known, allowing an estimate based on the rate of computation. "Cost", when the training cost is known and the compute is estimated through the hardware usage budget. "Benchmarks", when the model's training compute was estimated using its benchmark performance.

#### Notes on our processing step for this indicator
Epoch AI lists one or more methods for how it found each model’s training compute. We count a model as “Reported by the developer” when one of them is “Reported”, and as “Estimated by Epoch AI” otherwise, including the few models whose method Epoch AI has not recorded yet. Models without a training compute figure have no value.


## Sources

These are the sources behind the data in this package. Each time series above names the ones it draws on in its citation.

### Epoch AI – Data on AI Models

Epoch AI tracks over 3,700 machine learning models, from the 1950s to today. For each model, it records details such as the publication date, the developer, the number of parameters, the size of the training data, and the amount of computation used to train it.

Epoch AI marks a model as notable if it met at least one of these criteria: it improved on the state of the art, was highly cited, had over a million monthly users, was historically significant, or cost over one million dollars to train.

Producer: Epoch AI  
Published: 2026-11-24  
Retrieved on: 2026-11-26  
Retrieved from: https://epoch.ai/data/ai-models  
Direct download: https://epoch.ai/data/epochdb/notable_ai_models.csv  
License: CC BY 4.0 (https://epoch.ai/data/ai-models)  

Citation: Epoch AI, ‘Data on AI models’. Published online at epoch.ai. Retrieved from ‘https://epoch.ai/data/ai-models’ [online resource]

    