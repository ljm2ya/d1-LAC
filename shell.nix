{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    # Python and essential tools
    python310
    python310Packages.pip
    python310Packages.virtualenv

    # System dependencies for Python packages
    stdenv.cc.cc.lib
    zlib

    # Git for installing git dependencies
    git

    # Optional: CUDA support (comment out if not using GPU)
    # cudatoolkit
    # cudnn
  ];

  shellHook = ''
    # Create virtual environment if it doesn't exist
    if [ ! -d .venv ]; then
      echo "Creating virtual environment..."
      python -m venv .venv
    fi

    # Activate virtual environment
    source .venv/bin/activate

    # Upgrade pip
    pip install --upgrade pip

    echo "Virtual environment activated. Install packages with:"
    echo "  pip install numpy==1.25.0 pandas torch==2.6.0 torchvision torchaudio"
    echo "  pip install transformers==4.49.0 accelerate==1.4.0 bitsandbytes==0.45.3"
    echo "  pip install peft==0.15.1 deepspeed==0.16.4 datasets==3.3.2"
    echo "  pip install tiktoken==0.9.0 wandb==0.15.3 sentencepiece evaluate"
    echo "  pip install scipy tqdm regex scikit-learn"
    echo "  pip install git+https://github.com/huggingface/trl.git@0f88c179e30b3439467942a08c3190f624d5c423"
    echo ""
    echo "Or create a requirements.txt and run: pip install -r requirements.txt"
  '';

  # Set environment variables for building Python packages
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
  ];
}
