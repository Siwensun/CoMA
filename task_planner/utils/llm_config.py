import os
import openai
import yaml
import re
import json
import re

#base_url="https://api.deepseek.com" # deepseek
#max_tokens=1024,
#temperature=0.6,
#stream=False

#base_url="https://dashscope.aliyuncs.com/compatible-mode/v1" # Qwen
#temperature=0.7,
#top_p=0.8,
#max_tokens=512,
#extra_body={
#    "repetition_penalty": 1.05,
#},

client = openai.OpenAI()

MODEL = "o3-mini" #"deepseek-reasoner" "qwen2.5-72b-instruct" "o3-mini"

def llm(prompt, stop=["\n"]):

    dialogs = [{"role": "user", "content": prompt}]

    completion = client.chat.completions.create(
        model=MODEL,
        messages=dialogs,
    )
    return completion.choices[0].message.content


def llm_sys_user(sys_prompt,user_prompt):
    completion = client.chat.completions.create(
        model= MODEL,
        messages=[
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": user_prompt
            }
        ]
        )
    return completion.choices[0].message.content