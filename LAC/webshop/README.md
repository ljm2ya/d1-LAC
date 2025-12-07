# LAC - WebShop

## Quickstart

1. **Create conda env**
    ```
    conda create -n babyai python=3.9
    conda activate webshop
    ```
2. **Install WebShop**
    
    Following the instruction in https://github.com/princeton-nlp/WebShop to install WebShop.


## Reproduce


### Evaluation on test environment

1. start a webpage environment following https://github.com/princeton-nlp/WebShop.

2. specify `PORT` in `jobs/LAC.sh`. Then run
    ```
    sh jobs/LAC.sh 0
    ```
    Change the --model_name_or_path in the script to evaluate other models. The number in the command line specifies the GPU id you want to use.
