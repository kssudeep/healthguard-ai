# Every agent loads models from the Hugging Face Hub: bound those calls before any agent runs.
from core.http_timeouts import install_hf_hub_timeouts

install_hf_hub_timeouts()
