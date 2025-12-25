import io
import os
import zipfile
import re
import json
import requests
import frontmatter
from openai import OpenAI
from tqdm.auto import tqdm
from dotenv import  load_dotenv
from minsearch import Index, VectorSearch
from sentence_transformers import SentenceTransformer
import numpy as np
load_dotenv()

API_KEY = os.getenv('OPENAI_API_KEY')
openai_client = OpenAI(api_key=API_KEY)


def read_repo_data(repo_owner: str, repo_name: str)-> list[dict[str, str|list[str]]]:
    """
    Download and parse all markdown files from a GitHub repository.
    
    Args:
        repo_owner: GitHub username or organization
        repo_name: Repository name
    
    Returns:
        List of dictionaries containing file content and metadata
    """
    prefix = 'https://codeload.github.com' 
    url = f'{prefix}/{repo_owner}/{repo_name}/zip/refs/heads/main'
    resp = requests.get(url, timeout=300)
    
    if resp.status_code != 200:
        raise Exception(f"Failed to download repository: {resp.status_code}")
    
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
    
        repository_data = []
        
        for file_info in zf.infolist():
            filename = file_info.filename
            if not filename.endswith(('.md', '.mdx')):
                continue
            try:
                with zf.open(file_info) as f:
                    content = f.read().decode(encoding='utf-8', errors='ignore')
                    post = frontmatter.loads(content)
                    data = post.to_dict()
                    data['filename'] = filename
                    repository_data.append(data)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        return repository_data
    


def sliding_window(seq: str, size: int, step: int) ->list[dict[str, int | str]]:
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    n = len(seq)
    result = []
    for i in range(0, n, step):
        chunk = seq[i:i+size]
        result.append({'start': i, 'chunk': chunk})
        if i + size >= n:
            break

    return result


def split_markdown_by_level(text: str, level: int=2) -> list[str]:
    """
    Split markdown text by a specific header level.
    
    :param text: Markdown text as a string
    :param level: Header level to split on
    :return: List of sections as strings
    """
    # This regex matches markdown headers
    # For level 2, it matches lines starting with "## "
    header_pattern = r'^(#{' + str(level) + r'} )(.+)$'
    pattern = re.compile(header_pattern, re.MULTILINE)

    # Split and keep the headers
    parts = pattern.split(text)
    
    secs = []
    for i in range(1, len(parts), 3):
        # We step by 3 because regex.split() with
        # capturing groups returns:
        # [before_match, group1, group2, after_match, ...]
        # here group1 is "## ", group2 is the header text
        header = parts[i] + parts[i+1]  # "## " + "Title"
        header = header.strip()

        # Get the content after this header
        content = ""
        if i+2 < len(parts):
            content = parts[i+2].strip()

        if content:
            sec = f'{header}\n\n{content}'
        else:
            sec = header
        secs.append(sec)
    
    return secs


def llm(prompt, model='gpt-4o-mini'):
    messages = [
        {"role": "user", "content": prompt}
    ]

    response = openai_client.responses.create(
        model='gpt-4o-mini',
        input=messages
    )

    return response.output_text

prompt_template = """
Split the provided document into logical sections
that make sense for a Q&A system.

Each section should be self-contained and cover
a specific topic or concept.

<DOCUMENT>
{document}
</DOCUMENT>

Use this format:

## Section Name

Section content with all relevant details

---

## Another Section Name

Another section content

---
""".strip()

def intelligent_chunking(text):
    prompt = prompt_template.format(document=text)
    response = llm(prompt)
    sec = response.split('---')
    sec = [s.strip() for s in sec if s.strip()]
    return sec


def text_search(query):
    return text_index.search(query, num_results=5)

def vector_search(query):
    q = embedding_model.encode(query)
    return vector_index.search(q, num_results=5)

def hybrid_search(query):
    text_results = text_search(query)
    vector_results = vector_search(query)
    
    # Combine and deduplicate results
    contents = set()
    combined_results = []

    for result in text_results + vector_results:
        if result['content'] not in contents:
            contents.add(result['content'])
            combined_results.append(result)
    
    return combined_results



repo_data = read_repo_data('github', 'site-policy')

repo_data_chunks = []

for doc in repo_data:
    doc_copy = doc.copy()
    doc_content = doc_copy.pop('content')
    sections = split_markdown_by_level(doc_content, level=2)
    for section in sections:
        section_doc = doc_copy.copy()
        section_doc['content'] = section
        repo_data_chunks.append(section_doc)
        
# for doc in tqdm(evidently_docs):
#     doc_copy = doc.copy()
#     doc_content = doc_copy.pop('content')

#     sections = intelligent_chunking(doc_content)
#     for section in sections:
#         section_doc = doc_copy.copy()
#         section_doc['section'] = section
#         evidently_chunks.append(section_doc)

question = 'What data does GitHub collect from users and how is it used?'

text_index = Index(
    text_fields=["content"],
    keyword_fields=[]
)

text_index.fit(repo_data_chunks)
text_search_result  = text_search(question)
print('Text search result: ', json.dumps(text_search_result))
print(f"\n\n")

embedding_model = SentenceTransformer('multi-qa-distilbert-cos-v1')
repo_data_embeddings = []

for chunk in tqdm(repo_data_chunks):
    v = embedding_model.encode(chunk)
    repo_data_embeddings.append(v)

repo_data_embeddings = np.array(repo_data_embeddings)
vector_index = VectorSearch()
vector_index.fit(repo_data_embeddings, repo_data_chunks)
vector_search_result  = vector_search(question)
print('Vector search result: ', json.dumps(vector_search_result))
print(f"\n\n")

hybrid_search_result  = hybrid_search(question)
print('Hybrid search result: ', json.dumps(hybrid_search_result))



print('Repo markdown count: ', len(repo_data))


        
        
