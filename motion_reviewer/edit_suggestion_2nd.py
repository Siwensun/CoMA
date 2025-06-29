from utils.create_prompt import get_prompt_ds_1,get_prompt_ds_2,get_sys_prompt1,get_sys_prompt2, ask_deepseek,ask_gpt,ask_Qwen
import json
import re
import time

def get_parts(sentence):
    body_parts = {}
    lines = sentence.strip().split('\n')
    for line in lines:
        if ':' in line:
            part, description = line.split(':', 1)
            part = part.strip()
            description = description.strip()
            body_parts[part] = description
    return body_parts


    
def generate_suggestion(txt_prompt,caption_prompt,file='output1.json',llm_model='gpt'):
    if os.path.exists(file):
        print("motion:{} hase been hanlded under path ({})".format(txt_prompt, file))
        return
    template1 = get_sys_prompt1()
    text_prompt = 'Motion Description: {}'.format(txt_prompt)
    if llm_model == 'gpt':
        completion1 = ask_gpt(template1, text_prompt,model='o3-mini')
    elif llm_model == 'Qwen':
        completion1 = ask_Qwen(template1, text_prompt)
    else:
        raise ValueError("Invalid llm_model. Choose 'gpt' or 'Qwen'.")
    #completion1 = ask_gpt(template1, text_prompt)
    text_prompt_body_part = get_parts(completion1.choices[0].message.content)
    text_prompt_body_part['motion'] = txt_prompt
    
    caption = "Motion Description: {}".format(caption_prompt)
    if llm_model == 'gpt':
        completion2 = ask_gpt(template1, caption,model='o3-mini')
    elif llm_model == 'Qwen':
        completion2 = ask_Qwen(template1, caption)
    else:
        raise ValueError("Invalid llm_model. Choose 'gpt' or 'Qwen'.")
    caption_body_part = get_parts(completion2.choices[0].message.content)
    caption_body_part['motion'] = caption_prompt

    template2 = get_sys_prompt2()
    ask = f"""
    Motion Description1:{text_prompt_body_part}
    Motion Description2:{caption_body_part}
    """
    if llm_model == 'gpt':
        completion3 = ask_gpt(template2, ask,model='o3-mini')
    elif llm_model == 'Qwen':
        completion3 = ask_Qwen(template2, ask)
    else:
        raise ValueError("Invalid llm_model. Choose 'gpt' or 'Qwen'.")
    answer = completion3.choices[0].message.content
    with open(file, 'w') as output_file:
        json_object = {
            "Original Body Part": text_prompt_body_part,
            "Caption Body Part": caption_body_part,
            "Edit Instruction":get_parts(answer)
        }
        output_file.write(json.dumps(json_object, indent=4) + "\n")
        
def generate_suggestion_deepseek(txt_prompt,caption_prompt,file='output1.json'):
    #if os.path.exists(file):
    #    print("motion:{} hase been hanlded under path ({})".format(txt_prompt, file))
    #    return
    text_prompt = get_prompt_ds_1(txt_prompt)
    completion1 = ask_deepseek(text_prompt)
    text_prompt_body_part = get_parts(completion1.choices[0].message.content)
    text_prompt_body_part['motion'] = txt_prompt
    
    caption = get_prompt_ds_1(caption_prompt)
    completion2 = ask_deepseek(caption)
    caption_body_part = get_parts(completion2.choices[0].message.content)
    caption_body_part['motion'] = caption_prompt

    #print(text_prompt_body_part)
    #print(caption_body_part)
    ask = get_prompt_ds_2(text_prompt_body_part,caption_body_part)
   
    completion3 = ask_deepseek(ask)
    answer = completion3.choices[0].message.content

    with open(file, 'w') as output_file:
        json_object = {
            "Original Body Part": text_prompt_body_part,
            "Caption Body Part": caption_body_part,
            "Edit Instruction":get_parts(answer)
        }
        output_file.write(json.dumps(json_object, indent=4) + "\n")


def sort_key(filename):
    match = re.search(r'(\d+)', filename) 
    return int(match.group(1)) if match else float('inf')

if __name__ == '__main__':
    import os
    import argparse
    print("############################################")
    print("LLM reasoning.................")
    parser = argparse.ArgumentParser(description="caption")
    parser.add_argument("--caption_dir", type=str,required=True)
    parser.add_argument("--prompt_dir", type=str,required=True)
    parser.add_argument("--instruction_dir", type=str,required=True)
    args = parser.parse_args()
    caption_dir = args.caption_dir
    prompt_dir = args.prompt_dir
    instrution_dir = args.instruction_dir
    os.makedirs(instrution_dir,exist_ok=True)
    instruction_name = []
    captions = []
    caption_list = sorted(os.listdir(caption_dir),key=sort_key)
    for caption_name in caption_list:
        print(caption_name)
        instruction_name.append(caption_name.split('.')[0].strip())
        caption_path = os.path.join(caption_dir,caption_name)
        with open(caption_path,'r') as f:
            for line in f.readlines():
                caption = line.strip()
                break
            captions.append(caption)
    text_prompts = []
    for prompt_name in instruction_name:
        print(prompt_name)
        prompt_path = os.path.join(prompt_dir,prompt_name+'.json')
        with open(prompt_path, "r") as file:
            prompt = json.load(file)['prompt']
            #prompt = json.load(file)['original prompt']
            text_prompts.append(prompt)
        
    for i, (caption, text_prompt) in enumerate(zip(captions,text_prompts)):
        print('Example {}:\n caption: {} \n prompt:{}\n'.format(i,caption,text_prompt))
        save_path = os.path.join(instrution_dir,'{}.json'.format(instruction_name[i]) )
        start = time.time()
        generate_suggestion(text_prompt,caption,save_path)
        #generate_suggestion_deepseek(text_prompt,caption,save_path)
        end = time.time()
        print(end-start,'s')