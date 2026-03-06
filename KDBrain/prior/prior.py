
import torch, json, httpx
from openai import OpenAI

def _get_fallback_prior(device):
    return {
        '1': torch.tensor([0.55, 0.15, 0.3]).to(device),
        '2': torch.tensor([0.25, 0.6, 0.15]).to(device),
        '3': torch.tensor([0.2, 0.3, 0.5]).to(device)
    }

def get_prior_distribution(device, api_key, base_url, model_name):

    if not api_key or "sk-" not in api_key:
        return _get_fallback_prior(device)

    try:
        client = OpenAI(api_key=api_key, base_url=base_url, http_client=httpx.Client())
    except:
        return _get_fallback_prior(device)

    client = OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)

    system_prompt = (
        "You are an expert in computational neuroscience and psychiatry. "
        "Your task is to estimate the functional connectivity importance (attention weights) between brain subnetworks for ASD diagnosis."
    )
    user_prompt = """
        We are diagnosing ASD using three functional subnetworks:
        1. Default Mode Network (DMN)
        2. Central Executive Network (CEN)
        3. Salience Network (SN)

        Please estimate the attention probability distribution (summing to 1) for each subnetwork when it aggregates information.
        Provide the weights for:
        - '1' (DMN) attending to [DMN, CEN, SN]
        - '2' (CEN) attending to [DMN, CEN, SN]
        - '3' (SN)  attending to [DMN, CEN, SN]

        Constraints:
        1. Output MUST be a valid JSON object with keys '1', '2', '3'.
        2. Each value must be a list of 3 floats summing to 1.0.

        Example format:
        {"1": [0.6, 0.2, 0.2], "2": [0.2, 0.5, 0.3], "3": [0.3, 0.2, 0.5]}
        """

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        prior_data = json.loads(content)
        priors = {}
        for k in ['1', '2', '3']:
            vals = torch.tensor(prior_data[k], dtype=torch.float32)
            vals = vals / vals.sum()
            priors[k] = vals.to(device)
        return priors
    except Exception as e:
        return _get_fallback_prior(device)
