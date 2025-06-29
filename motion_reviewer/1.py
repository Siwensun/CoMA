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


    
def generate_suggestion(txt_prompt,file='output1.json',llm_model='gpt'):
    if os.path.exists(file):
        print("motion:{} hase been hanlded under path ({})".format(txt_prompt, file))
        return
    template1 = get_sys_prompt1()
    text_prompt = 'Motion Description: {}'.format(txt_prompt)
    if llm_model == 'gpt':
        completion1 = ask_gpt(template1, text_prompt)
    elif llm_model == 'Qwen':
        completion1 = ask_Qwen(template1, text_prompt)
    else:
        raise ValueError("Invalid llm_model. Choose 'gpt' or 'Qwen'.")
    #completion1 = ask_gpt(template1, text_prompt)
    text_prompt_body_part = get_parts(completion1.choices[0].message.content)
    text_prompt_body_part['motion'] = txt_prompt
    
    caption_body_part = {
        "Right arm": "None",
        "Left arm": "None",
        "Right leg": "None",
        "Left leg": "None",
        "motion": "None", 
    }
    
    
    template2 = get_sys_prompt2()
    ask = f"""
    Motion Description1:{text_prompt_body_part}
    Motion Description2:{caption_body_part}
    """
    if llm_model == 'gpt':
        completion3 = ask_gpt(template2, ask)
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
        


def sort_key(filename):
    match = re.search(r'(\d+)', filename) 
    return int(match.group(1)) if match else float('inf')

if __name__ == '__main__':
    import os
    import argparse
    print("############################################")
    print("LLM reasoning.................")
    parser = argparse.ArgumentParser(description="caption")
    parser.add_argument("--prompt_dir", type=str,default="/extra/xielab0/shanlins/CoMa/results/motion-fix/prompt")
    parser.add_argument("--instruction_dir", type=str,default="/extra/xielab0/shanlins/CoMa/results/motion-fix/edit_instruction")
    args = parser.parse_args()
    
    prompt_dir = args.prompt_dir
    instrution_dir = args.instruction_dir
    os.makedirs(instrution_dir,exist_ok=True)
    instruction_name = []
    
    
    text_prompts = []
    for prompt_name in os.listdir(prompt_dir):
        print(prompt_name)
        prompt_path = os.path.join(prompt_dir,prompt_name)
        with open(prompt_path, "r") as file:
            prompt = json.load(file)['prompt']
            #prompt = json.load(file)['original prompt']
            text_prompts.append(prompt)
            instruction_name.append(prompt_name.split('.')[0])
        
    for i, text_prompt in enumerate(text_prompts):
        print('Example {}:\n\n prompt:{}\n'.format(i,text_prompt))
        save_path = os.path.join(instrution_dir,'{}.json'.format(instruction_name[i]) )
        start = time.time()
        generate_suggestion(text_prompt,save_path)
        #generate_suggestion_deepseek(text_prompt,caption,save_path)
        end = time.time()
        print(end-start,'s')