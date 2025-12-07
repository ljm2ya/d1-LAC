import os
import transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
import torch
from transformers.generation.stopping_criteria import StoppingCriteria,StoppingCriteriaList,STOPPING_CRITERIA_INPUTS_DOCSTRING,add_start_docstrings
import yaml
import json
import sys
import numpy as np
import random
import requests
from bs4 import BeautifulSoup
from bs4.element import Comment
import argparse
import copy

class MyStopping(StoppingCriteria):
    def __init__(self,start_length, tokenizer,stop_str):
        super().__init__()
        self.tokenizer = tokenizer
        self.stop_str = stop_str
        self.start_length = start_length
    
    @add_start_docstrings(STOPPING_CRITERIA_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs):
        # if self.tokenizer.decode(input_ids[0].detach().cpu().numpy().tolist()).endswith(self.stop_str):
        if all([self.stop_str in s for s in self.tokenizer.batch_decode(input_ids[:, self.start_length:])]):
            return True
        return False

def get_stopping(start_length, stop_strs):
    stopping = StoppingCriteriaList()
    for s in stop_strs:
        stopping.append(MyStopping(start_length, tokenizer,s))
    return stopping

class MyStoppingCount(StoppingCriteria):
    def __init__(self,start_length, tokenizer,stop_str, stop_count):
        super().__init__()
        self.tokenizer = tokenizer
        self.stop_str = stop_str
        self.stop_count = stop_count
        self.start_length = start_length
    
    @add_start_docstrings(STOPPING_CRITERIA_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs):
        # if self.tokenizer.decode(input_ids[0].detach().cpu().numpy().tolist()).endswith(self.stop_str):
        if all([s.count(self.stop_str) >= self.stop_count for s in self.tokenizer.batch_decode(input_ids[:, self.start_length:])]):
            return True
        return False

def get_stopping_count(start_length, stop_strs):
    stopping = StoppingCriteriaList()
    for s,c in stop_strs:
        stopping.append(MyStoppingCount(start_length, tokenizer,s,c))
    return stopping

def llm(prompt, stop=["\n"]):
    torch.cuda.empty_cache()

    input_tok = tokenizer([prompt], add_special_tokens=ADD_SPECIAL_TOKENS)
    input_ids = torch.LongTensor(input_tok['input_ids']).to(model.device)

    stopping = get_stopping_count(input_ids.shape[-1], [
        ('\n', 1)])

    outputs = model.generate(
        input_ids=input_ids,
        past_key_values=None,
        use_cache=True,
        max_new_tokens= 100,
        output_scores=True,
        return_dict_in_generate=True,
        stopping_criteria=stopping,
        pad_token_id = tokenizer.pad_token_id,
        eos_token_id = tokenizer.eos_token_id,
        do_sample = False,
    )
    
    tokenized_texts = outputs.sequences[:,input_ids.shape[-1]:]
    output = tokenizer.batch_decode(tokenized_texts, skip_special_tokens=True)[0]
    output = output.strip()

    torch.cuda.empty_cache()

    return output

def clean_str(p):
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")

def tag_visible(element):
    ignore = {'style', 'script', 'head', 'title', 'meta', '[document]'}
    return (
        element.parent.name not in ignore and not isinstance(element, Comment)
    )

def webshop_text(session, page_type, query_string='', page_num=1, asin='', options={}, subpage='', **kwargs):
    if page_type == 'init':
        url = (
            f'{WEBSHOP_URL}/{session}'
        )
    if page_type == 'search':
        url = (
            f'{WEBSHOP_URL}/search_results/{session}/'
            f'{query_string}/{page_num}'
        )
    elif page_type == 'item':
        url = (
            f'{WEBSHOP_URL}/item_page/{session}/'
            f'{asin}/{query_string}/{page_num}/{options}'
        )
    elif page_type == 'item_sub':
        url = (
            f'{WEBSHOP_URL}/item_sub_page/{session}/'
            f'{asin}/{query_string}/{page_num}/{subpage}/{options}'
        )
    elif page_type == 'end':
        url = (
            f'{WEBSHOP_URL}/done/{session}/'
            f'{asin}/{options}'
        )
    # print(url)
    html = requests.get(url).text
    html_obj = BeautifulSoup(html, 'html.parser')
    texts = html_obj.findAll(text=True)
    visible_texts = list(filter(tag_visible, texts))
    # visible_texts = [str(text).strip().strip('\\n') for text in visible_texts]
    # if page_type == 'end': import pdb; pdb.set_trace()
    if False:
        # For `simple` mode, return just [SEP] separators
        return ' [SEP] '.join(t.strip() for t in visible_texts if t != '\n')
    else:
        # Otherwise, return an observation with tags mapped to specific, unique separators
        observation = ''
        option_type = ''
        options = {}
        asins = []
        cnt = 0
        prod_cnt = 0
        just_prod = 0
        for t in visible_texts:
            if t == '\n': continue
            if t.replace('\n', '').replace('\\n', '').replace(' ', '') == '': continue
            # if t.startswith('Instruction:') and page_type != 'init': continue
            # print(t.parent.name, t)
            if t.parent.name == 'button':  # button
                processed_t = f'\n[{t}] '
            elif t.parent.name == 'label':  # options
                if f"'{t}'" in url:
                    processed_t = f'[[{t}]]'
                    # observation = f'You have clicked {t}.\n' + observation
                else:
                    processed_t = f'[{t}]'
                options[str(t)] = option_type
                # options[option_type] = options.get(option_type, []) + [str(t)]
            elif t.parent.get('class') == ["product-link"]: # product asins
                processed_t = f'\n[{t}] '
                if prod_cnt >= 3:
                    processed_t = ''
                prod_cnt += 1
                asins.append(str(t))
                just_prod = 0
            else: # regular, unclickable text
                processed_t =  '\n' + str(t) + ' '
                if cnt < 2 and page_type != 'init': processed_t = ''
                if just_prod <= 2 and prod_cnt >= 4: processed_t = ''
                option_type = str(t)
                cnt += 1
            just_prod += 1
            observation += processed_t
        info = {}
        if options:
            info['option_types'] = options
        if asins:
            info['asins'] = asins
        if 'Your score (min 0.0, max 1.0)' in visible_texts:
            idx = visible_texts.index('Your score (min 0.0, max 1.0)')
            info['reward'] = float(visible_texts[idx + 1])
            observation = 'Your score (min 0.0, max 1.0): ' + (visible_texts[idx + 1])
        return clean_str(observation), info

class webshopEnv:
    def __init__(self):
        self.sessions = {}
  
    def step(self, session, action):
        done = False
        observation_ = None
        if action == 'reset':
            self.sessions[session] = {'session': session, 'page_type': 'init'}
        elif action.startswith('think['):
            observation = 'OK.'
        elif action.startswith('search['):
            assert self.sessions[session]['page_type'] == 'init'
            query = action[7:-1]
            self.sessions[session] = {'session': session, 'page_type': 'search',
                                'query_string': query, 'page_num': 1}
        elif action.startswith('click['):
            button = action[6:-1]
            if button == 'Buy Now':
                assert self.sessions[session]['page_type'] == 'item'
                self.sessions[session]['page_type'] = 'end'
                done = True
            elif button == 'Back to Search':
                assert self.sessions[session]['page_type'] in ['search', 'item_sub', 'item']
                self.sessions[session] = {'session': session, 'page_type': 'init'}
            elif button == 'Next >':
                assert False # ad hoc page limitation
                assert self.sessions[session]['page_type'] == 'search'
                self.sessions[session]['page_num'] += 1
            elif button == '< Prev':
                assert self.sessions[session]['page_type'] in ['search', 'item_sub', 'item']
                if self.sessions[session]['page_type'] == 'search':
                    assert False
                    self.sessions[session]['page_num'] -= 1
                elif self.sessions[session]['page_type'] == 'item_sub':
                    self.sessions[session]['page_type'] = 'item'
                elif self.sessions[session]['page_type'] == 'item':
                    self.sessions[session]['page_type'] = 'search'
                    self.sessions[session]['options'] = {}
            elif button in ACTION_TO_TEMPLATE:
                assert self.sessions[session]['page_type'] == 'item'
                self.sessions[session]['page_type'] = 'item_sub'
                self.sessions[session]['subpage'] = button
            else:
                if self.sessions[session]['page_type'] == 'search':
                    assert button in self.sessions[session].get('asins', [])  # must be asins
                    self.sessions[session]['page_type'] = 'item'
                    self.sessions[session]['asin'] = button
                elif self.sessions[session]['page_type'] == 'item':
                    assert 'option_types' in self.sessions[session]
                    assert button in self.sessions[session]['option_types'], (button, self.sessions[session]['option_types'])  # must be options
                    option_type = self.sessions[session]['option_types'][button]
                    if not 'options' in self.sessions[session]:
                        self.sessions[session]['options'] = {}
                    self.sessions[session]['options'][option_type] = button
                    observation_ = f'You have clicked {button}.'
        else:
            assert False
        observation, info = webshop_text(**self.sessions[session])
        if observation_:
            observation = observation_
        self.sessions[session].update(info)
        reward = info.get('reward', 0.0)
        return observation, reward, done

# trivial search & item, choose option
prompt1 = """Webshop 
Instruction:  
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars 
[Search]  

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B078GWRC1J] 
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B078GTKVXY] 
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B08KBVJ4XN] 
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack) 
$15.95  
Critic: The item required in the instruction is 'bright citrus deodorant for sensitive skin'. I have searched '3 ounce bright citrus deodorant sensitive skin', which is similar to the required item. I also see that [B078GWRC1J] is bright citrus deodorant. This step is GOOD.

Action: click[B078GWRC1J]
Observation: 
[Back to Search] 
[< Prev] 
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
Price: $10.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Buy Now]  
Critic: I have clicked [B078GWRC1J] and found that this item is 'bright citrus deodorant' and it can satisfy the attributes in instruction, which is '3 ounce' and 'price lower than 50.00 dollars'. This step is GOOD.

Action: click[bright citrus]
Observation: You have clicked bright citrus. 
Critic: I have clicked [bright cirtrus] to choose the option that satisfies the instruction. This step is GOOD.

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1). 
Critic: I have clicked [3 ounce (pack of 1)] to choose the option that satisfies the instruction. This step is GOOD.

Action: click[Buy Now]
Observation: Your score (min 0.0, max 1.0): 1.0
Critic: I have bought the item that satisfies the instruction. This step is GOOD.
"""

# trivial search & item, choose option
prompt1_actonly = """Webshop 
Instruction:  
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars 
[Search]  

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B078GWRC1J] 
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B078GTKVXY] 
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B08KBVJ4XN] 
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack) 
$15.95  

Action: click[B078GWRC1J]
Observation: 
[Back to Search] 
[< Prev] 
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
Price: $10.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Buy Now]  

Action: click[bright citrus]
Observation: You have clicked bright citrus. 

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1). 

Action: click[Buy Now]
"""

judge_prefix = 'STATUS: '
succ_word = 'GOOD'
fail_word = 'BAD'

succ_sentence = judge_prefix + succ_word
fail_sentence = judge_prefix + fail_word

prompt1_experience = f'''Given you a trajectory interacting with a web shopping environment, your task is to predict whether the current trajectory will buy the expected item successfully or not. Please use '{succ_sentence}' to denote success and use '{fail_sentence}' to denote failure.

Here is a successful trajectory:
{prompt1}

Here is the task you need to predict:
'''

prompt1_critic = f'''Given you a trajectory interacting with a web shopping environment, your task is to evaluate whether the current action can lead to buy the expected item successfully or not. Please end your response with 'This step is GOOD.', 'This step is BAD.' or 'This step is UNKNOWN.'

Here is a successful trajectory:
{prompt1}

Here is the task you need to evaluate:
'''

prompt1_future = prompt1

def comput_output_logp_norm(model,prompt,output,tokenizer):
    torch.cuda.empty_cache()
    with torch.no_grad():
        input_tok=tokenizer([prompt],add_special_tokens=ADD_SPECIAL_TOKENS,padding=True)
        output_tok = tokenizer([prompt+output],add_special_tokens=ADD_SPECIAL_TOKENS,padding=True)

        # input_ids=torch.LongTensor(input_tok['input_ids']).to(model.device)
        input_ids=torch.LongTensor(input_tok['input_ids'])
        # attention_mask=torch.LongTensor(input_tok['attention_mask']).to(model.device)
        output_ids=torch.LongTensor(output_tok['input_ids']).to(model.device)
        output_attention_mask=torch.LongTensor(output_tok['attention_mask']).to(model.device)

        l1 = input_ids.shape[-1]
        # l2 = output_ids.shape[-1]

        # assert (input_ids != output_ids[:,:l1]).sum().item(////////) == 0
        res = model(output_ids[:,:-1], output_attention_mask[:,:-1])
        
        # logp = (torch.log(torch.softmax(res[0][0][l1-1:],dim=-1))[torch.arange(l2-l1),output_ids[0][l1:]]).mean().item()
        # logp = torch.log_softmax(res.logits[0, l1-1:], dim=-1).gather(1, output_ids[:,l1:].transpose(0,1)).mean().item()
        logp = torch.log_softmax(res.logits[0, l1-1:], dim=-1).gather(1, output_ids[:,l1:].transpose(0,1)).sum().item()
    
    del input_ids
    del output_ids
    del output_attention_mask
    del res

    return logp

def generate_future(idx, model, init_prompt_critic, init_prompt, action, tokenizer, predict_step):
    # generate (o,a)*predict_step+(o,)
    future = ''
    action = action.strip()
    init_prompt = init_prompt+ f' {action}\n'
    init_prompt_critic = init_prompt_critic+ f' {action}\n'

    rollout_env = webshopEnv()
    rollout_env.sessions[idx] = copy.deepcopy(env.sessions[idx])
    done = False
    res = None
    for i in range(predict_step):
        try:
            res = rollout_env.step(idx, action)
            observation = res[0]
        except AssertionError:
            observation = 'Invalid action!'

        if action.startswith('think'):
            observation = 'OK.'
        
        if res is not None and res[2]:
            future += f'Observation: {observation}\n'
            critic_info = generate_critic(model,init_prompt_critic+future+'Critic:',tokenizer)
            future += f'Critic: {critic_info}\n\n'
            done = True
            break
        else:
            future += f'Observation: {observation}\n'
            critic_info = generate_critic(model,init_prompt_critic+future+'Critic:',tokenizer)
            future += f'Critic: {critic_info}\n\nAction:'
            action = llm(init_prompt+future,stop=['\n']).lstrip(' ')
            future += f' {action}\n'
    
    if not done:
        try:
            res = rollout_env.step(idx, action)
            observation = res[0]
        except AssertionError:
            observation = 'Invalid action!'

        if action.startswith('think'):
            observation = 'OK.'

        future += f'Observation: {observation}\n'
        critic_info = generate_critic(model,init_prompt_critic+future+'Critic:',tokenizer)
        future += f'Critic: {critic_info}\n\n'

    return future

def generate_critic(model, prompt, tokenizer):
    
    torch.cuda.empty_cache()

    input_tok=tokenizer([prompt], add_special_tokens=ADD_SPECIAL_TOKENS)
    input_ids=torch.LongTensor(input_tok['input_ids']).to(model.device)
    
    # stopping = get_stopping(input_ids.shape[-1], ['\n'])
    stopping = get_stopping_count(input_ids.shape[-1], [
        ('\n', 1),])
    outputs = model.generate(
        input_ids=input_ids,
        past_key_values=None,
        use_cache=True,
        max_new_tokens=1024,
        output_scores=True,
        return_dict_in_generate=True,
        stopping_criteria=stopping,
        pad_token_id = tokenizer.pad_token_id,
        eos_token_id = tokenizer.eos_token_id,
        do_sample = False,
    )
    tokenized_texts = outputs.sequences[:,input_ids.shape[-1]:]
    output = tokenizer.batch_decode(tokenized_texts, skip_special_tokens=True)[0]

    del input_ids
    del outputs

    output = output.split('\n')[0].strip()
    
    torch.cuda.empty_cache()
    
    return output

def generate_from_prompt_experience_grounded_decoding(idx, model, prompt, prompt_critic, prompt_future, prompt_experience, tokenizer, predict_step = -1 ,max_length=256, temperature=0, top_p=1, num_beams=5, num_return_sequences = 4, valid_actions=None):
    # lora_to_base(model)
    ######################## generate action candidates ########################
    torch.cuda.empty_cache()
    input_tok=tokenizer([prompt], add_special_tokens=ADD_SPECIAL_TOKENS,padding=True)
    input_ids=torch.LongTensor(input_tok['input_ids']).to(model.device)
    attention_mask=torch.LongTensor(input_tok['attention_mask']).to(model.device)
    generation_config = transformers.GenerationConfig(
        # temperature=temperature,
        num_beams=num_beams,
        # num_beam_groups=5,
        # diversity_penalty=1.0,
        top_p=top_p,
        # do_sample=True,
        num_return_sequences = num_return_sequences,
        output_scores=True,
        return_dict_in_generate=True,
        pad_token_id = tokenizer.pad_token_id,
        eos_token_id = tokenizer.eos_token_id,
    )
    stopping = get_stopping(input_ids.shape[-1], ['\n'])
    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_length,
        generation_config=generation_config,
        stopping_criteria=stopping,
    )
    tokenized_texts = outputs.sequences[:,input_ids.shape[-1]:]
    texts = tokenizer.batch_decode(tokenized_texts, skip_special_tokens=True)

    del input_ids
    del attention_mask
    del outputs
    del tokenized_texts

    torch.cuda.empty_cache()

    texts = [t.split('\n')[0].strip() + '\n' for t in texts]
    texts = list(np.unique(texts))
    old_texts = [str(t) for t in texts]
    texts = old_texts
    
    # if len(texts) == 0:
    #     texts.append(random.choice(valid_actions) + '\n')
    
    
    # while len(texts) < num_return_sequences:
    #     t = random.choice(valid_actions)
    #     if not t in texts:
    #         texts.append(t + '\n')
    
    ######################## experience grounded decoding ########################
    if predict_step!=-1:
        # base_to_lora(model)
        texts_future = [generate_future(idx, model, prompt_critic, prompt_future, t, tokenizer, predict_step) for t in texts]
        # lora_to_base(model)
    else:
        texts_future = ['' for t in texts]

    # base_to_lora(model) 

    scores = [comput_output_logp_norm(model, prompt, t, tokenizer) for t in texts]
    # scores = outputs.sequences_scores.cpu().tolist()

    # scores_experience_fail = [comput_output_logp_norm(model, 
    #                             prompt_experience +' '+ texts[i] + texts_future[i], 
    #                             fail_sentence, tokenizer) for i in range(len(texts))]
    scores_experience_fail = [comput_output_logp_norm(model, 
                                prompt_experience + texts[i] + texts_future[i], 
                                fail_sentence, tokenizer) for i in range(len(texts))]
    # scores_experience_succ = [comput_output_logp_norm(model, 
    #                             prompt_experience + ' '+texts[i] + texts_future[i], 
    #                             succ_sentence, tokenizer) for i in range(len(texts))]
    scores_experience_succ = [comput_output_logp_norm(model, 
                                prompt_experience +texts[i] + texts_future[i], 
                                succ_sentence, tokenizer) for i in range(len(texts))]
    # normalization
    logsumexp = np.log(sum([np.exp(s) for s in scores]))
    scores = [s - logsumexp for s in scores]
    for i in range(len(texts)):
        logsumexp = np.log(np.exp(scores_experience_fail[i]) + np.exp(scores_experience_succ[i]))
        scores_experience_fail[i] -= logsumexp
        scores_experience_succ[i] -= logsumexp

    alpha = 1.0 # TODO: adjust
    beta1 = 0 # -0.5 # - np.log(2.0)
    beta2 = 0 # 0.5 # np.log(2.0)
    scores_experience = [scores_experience_succ[i] - scores_experience_fail[i]for i in range(len(texts))] 
    scores_final = [scores[i] + scores_experience[i] * alpha * \
                     (scores_experience[i] < beta1 or scores_experience[i] > beta2)  for i in range(len(texts))] 
    text_chosen = texts[np.argmax(scores_final)].strip()
    # text_chosen = texts[0].strip()

    msg = ''
    for i in range(len(texts)):
        msg += f'[{scores_experience_succ[i]:.5f} - {scores_experience_fail[i]:.5f} = {scores_experience[i]:.5f}; {scores[i]:.5f} => {scores_final[i]:.5f}]: {texts[i]}{texts_future[i]}'

    # text_chosen = texts[0]
    # msg = ''
    
    return text_chosen, msg

def webshop_run(idx, init_prompt, init_prompt_critic, init_prompt_future, init_prompt_experience, to_print=True):
    action = 'reset'
    prompt = ''
    for i in range(15):
        try:
            res = env.step(idx, action)
            observation = res[0]
        except AssertionError:
            observation = 'Invalid action!'

        if action.startswith('think'):
            observation = 'OK.'

        if i:
            critic_info = generate_critic(model,f'{init_prompt_critic}{prompt[-(9600-len(init_prompt)):]} {action}\nObservation: {observation}\nCritic:',tokenizer)

        if to_print:
            if i:
                print(f'==>>\nAction Choosing Message:\n{msg}<<==')
                print(f'Action: {action}\nObservation: {observation}\nCritic: {critic_info}\n')
            else:
                print(f'Action: {action}\nObservation: {observation}\n')
            sys.stdout.flush()
        if i:
            prompt += f' {action}\nObservation: {observation}\nCritic: {critic_info}\n\nAction:'
        else:
            prompt += f'Action:'
            init_prompt = init_prompt+f'{observation}\n\n'
            init_prompt_critic = init_prompt_critic+f'{observation}\n\n'
            init_prompt_future = init_prompt_future+f'{observation}\n\n'
            init_prompt_experience = init_prompt_experience+f'{observation}\n\n'

        if res[2]:  
            return res[1]

        action,msg = generate_from_prompt_experience_grounded_decoding(idx,model,init_prompt+prompt[-(9600-len(init_prompt)):],init_prompt_critic+prompt[-(9600-len(init_prompt)):],init_prompt_future+prompt[-(9600-len(init_prompt)):],init_prompt_experience+prompt[-(9600-len(init_prompt)):],tokenizer,predict_step=2,max_length=128,temperature=0,top_p=1,num_beams=5,num_return_sequences=5)
        torch.cuda.empty_cache()

    return 0

def run_episodes(prompt,prompt_critic,prompt_future,prompt_experience, n=50):
    rs = []
    cnt = 0
    for i in range(n):
        print('-----------------')
        print(i)
        try:
            r = webshop_run(f'fixed_{i}', prompt,prompt_critic,prompt_future,prompt_experience, to_print=True)
        except AssertionError:
            r = 0
            cnt += 1
        rs.append(r)
        if (i+1) % 1 == 0:
            r, sr, fr = sum(rs) / len(rs), len([_ for _ in rs if _ == 1]) / len(rs), cnt / len(rs)
            print(i+1, r, sr, fr)
            print('-------------')
    r, sr, fr = sum(rs) / len(rs), len([_ for _ in rs if _ == 1]) / n, cnt / n
    print(r, sr, fr)
    return rs


parser = argparse.ArgumentParser()
parser.add_argument('--port',required=True,type=int)
parser.add_argument('--model_name_or_path',required=True,type=str)
parser.add_argument('--add_special_tokens',required=True,type=bool)
args = parser.parse_args()

model_name_or_path = args.model_name_or_path
ADD_SPECIAL_TOKENS = args.add_special_tokens
model = transformers.AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch.float16,device_map='auto')
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path,padding_side='left')
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
model.eval()

WEBSHOP_URL = f"http://localhost:{args.port}"
ACTION_TO_TEMPLATE = {
    'Description': 'description_page.html',
    'Features': 'features_page.html',
    'Reviews': 'review_page.html',
    'Attributes': 'attributes_page.html',
}
env = webshopEnv()

res1 = run_episodes(prompt1,prompt1_critic,prompt1_future,prompt1_experience, 100)