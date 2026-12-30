pip install torch --index-url https://download.pytorch.org/whl/cu135
pip install -r requirements.txt
python inference_chat.py -t tokenizers/tokenizer.json -c configs/chat_config.yaml -m models/model.pt