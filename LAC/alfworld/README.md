# LAC - ALFWorld

## Quickstart

1. **Create conda env**
    ```
    conda create -n alfworld python=3.9
    conda activate alfworld
    ```
2. **Install ALFWorld**

    Following the instruction in https://github.com/alfworld/alfworld. We recommend to install from source.

3. **Install other packages required**

    ```
    pip install -r requirements.txt
    ```

## Reproduce

### Fine-tuning critic

Change the ``model_name_or_path`` and ``base_model_name`` in the first cell in `train_critic_succ12_fail6_good_bad.ipynb`, and run this `.ipynb`

### Evaluation on 134 unseen evaluation games

Our method and some other ablation studies for each component are written in `{LAC,LAC-wocritic,critic-only,LAC-woreflection,LAC-worollout}.ipynb`. Change the ``model_name_or_path`` and ``peft_model_path`` in the first cell, and run it. `peft_model_path` should be specified as the path to the fine-tuned model.
