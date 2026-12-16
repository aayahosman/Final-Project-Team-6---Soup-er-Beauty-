## Dataset 1: Identifying Themes Discussed in Reddit with Topic Modeling

### Overview
This dataset contains Reddit threads and associated comments that mention our five selected K-dramas: *Mask Girl*, *True Beauty*, *My ID Is Gangnam Beauty*, *Birth of a Beauty*, and *Boys Over Flowers*. We conduct topic modeling here to identify the themes discussed on Reddit in general surrounding these K-dramas and then narrow down to topics related to our research questions. We additionally run LLM classification using Qwen to get beauty classifications with more detailed dimensions and semantic understanding on a large dataset. 

### Data Collection

1. Used the provided Reddit Search Engine Streamlit to search for and download Reddit threads/comments by searching the title of each drama, or for specific threads in subreddits.
2. Exported the thread metadata into separate JSONL files.
3. Used the thread ids to query the submissions and comments tables in the kdrama_reddit.duckdb database using given code.
4. Extracted the thread submissions and comments and exported into JSONL files.
5. Consolidated the exported files into a single DataFrame and saved the master dataset as a CSV file.
6. Conducted topic modeling via LDA to find themes across all documents.
7. Conducted semantic analysis by BERTopic
8. Ran LLM classifcation on HPC and saved results into a Streamlit dashboard