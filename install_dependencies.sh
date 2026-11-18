#!/usr/bin/env bash
# download the key to system keyring
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
| gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null

# add signed entry to apt sources and configure the APT client to use Intel repository:
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update
sudo apt install intel-oneapi-toolkit
sudo apt install libomp-dev
sudo apt install doxygen
sudo apt install python3-pip python3-venv
python3 -m venv pyenv
source pyenv/bin/activate
pip install torch numpy  pyyaml scipy tqdm
pip install -r requirements.txt
pip install -r requirements-extra.txt
pip install -r requirements-lock.txt
