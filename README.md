# CritiqueNet: Multi-Agent LLM Framework with RAG for Automated Scholarly Paper Review

![CritiqueNet](./Images/CritiqueNet_Outline.png)

## Overview
Peer review is the backbone of scientific progress, but it is both expertise-intensive and time-consuming. CritiqueNet introduces a multi-agent framework that leverages Large Language Models (LLMs) combined with Retrieval-Augmented Generation (RAG) to automate and aid the scholarly paper review process.

CritiqueNet supports two main tasks:
1. Review Generation – Produces full-text critiques of submitted paper drafts.
2. Acceptance Classification – Determines whether a paper is likely to be accepted or rejected.

By combining multiple LLM agents with role-specific prompts and an optional RAG component, CritiqueNet provides more critical, structured, and contextually aware reviews than baseline single-model approaches.

## Dataset
CritiqueNet uses the PeerRead v1 dataset (Kang et al., 2018), containing:
+ 14.7K papers (ICLR, NeurIPS, ACL, CoNLL, arXiv).
+ 10.7K expert-written peer reviews.
+ Acceptance/rejection labels and aspect-based scores (e.g., clarity, substance).

Reference: [PeerRead Dataset](https://github.com/allenai/PeerRead)

## Usage
Use the provided IPython notebook, designed to run the program on Google Colaboratory (`CS93_LLM_Final_Project.ipynb`). 

Note: CritiqueNet currently supports Gemini proprietary models only. Therefore, make sure to use your Gemini API key when executing the program.

Here is one possible way to run the program:

```
python main.py -m gemini-2.5-flash --rag --rag-top-k 5
```

Which employs:
+ Gemini 2.5 Flash as the models used throughout the agents in CritiqueNet and the Baseline model.
+ RAG
+ K=5 parameter for choosing the top chuncks in RAG
