# Text Preprocessing Pipeline

## Overview

A modular NLP text preprocessing pipeline built in Python for preparing raw text data for machine learning and natural language processing tasks.

## Features

* Text cleaning (lowercasing, punctuation/special character removal)
* Custom regex-based tokenization
* Stopword removal using NLTK
* Lemmatization with WordNetLemmatizer
* Optional stemming comparison
* Single text and batch CSV processing
* Saves processed dataset output to CSV

## Project Structure

Text_Preprocessing_Pipeline/

* main.py
* preprocessing.py
* dataset.csv
* processed_output.csv
* README.md

## Installation

```bash
pip install nltk pandas
```

## Run

```bash
python main.py
```

## Example

**Input:**
`I am loving the new AI tools! They are running amazingly well.`

**Output:**
`['loving', 'new', 'ai', 'tool', 'running', 'amazingly', 'well']`

## Technologies Used

* Python
* NLTK
* Pandas
* Regex (`re`)
