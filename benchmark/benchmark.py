import os
import numpy as np
import nltk
from config import OPENROUTER_API_KEY, MODEL_NAME, BASE_URL
from openai import OpenAI
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

openrouter_api_key = OPENROUTER_API_KEY
model_name = MODEL_NAME

client = OpenAI(
    base_url=BASE_URL,
    api_key=openrouter_api_key,
)

print("Загрузка модели эмбеддингов")
embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

print("Модель загружена.\n")
DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset.json")
try:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        DATASET = json.load(f)
except FileNotFoundError:
    print(f"Файл {DATASET_PATH} не найден.")

def generate_answer(query: str) -> str:
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Ты тестовая модель для бенчмарка. Отвечай умеренно кратко и по делу на русском языке."},
                {"role": "user", "content": query}
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Ошибка при обращении к API: {e}")
        return ""

def calculate_metrics(expected: str, generated: str) -> dict:
    metrics = {}
    
    expected_tokens = nltk.word_tokenize(expected.lower(), language="russian")
    generated_tokens = nltk.word_tokenize(generated.lower(), language="russian")

    bleu = nltk.translate.bleu_score.sentence_bleu([expected_tokens], generated_tokens, weights=(0.5, 0.5, 0, 0))
    metrics['BLEU'] = round(bleu, 4)

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    rouge_scores = scorer.score(expected.lower(), generated.lower())
    metrics['ROUGE-L_f1'] = round(rouge_scores['rougeL'].fmeasure, 4)
    
    emb_expected = embedding_model.encode([expected])
    emb_generated = embedding_model.encode([generated])
    cos_sim = cosine_similarity(emb_expected, emb_generated)[0][0]
    metrics['Semantic_Similarity'] = round(float(cos_sim), 4)
    
    return metrics

def run_benchmark():
    """Запускает прогон бенчмарка по датасету."""
    print(f"--- Запуск бенчмарка для модели: {model_name} ---")
    
    results = []
    
    for i, item in enumerate(DATASET):
        query = item["query"]
        expected = item["expected"]
        
        print(f"\n[Тест {i+1}/{len(DATASET)}]")
        print(f"Запрос: {query}")
        print(f"Ожидается: {expected}")
        
        generated = generate_answer(query)
        print(f"Сгенерировано: {generated}")
        
        if not generated:
            print("Пропуск метрик из-за пустой генерации.")
            continue
            
        metrics = calculate_metrics(expected, generated)
        print(f"Метрики: {metrics}")
        
        results.append(metrics)
        
    if results:
        print("\n=== ИТОГОВЫЕ СРЕДНИЕ РЕЗУЛЬТАТЫ ===")
        avg_bleu = np.mean([r['BLEU'] for r in results])
        avg_rouge = np.mean([r['ROUGE-L_f1'] for r in results])
        avg_sim = np.mean([r['Semantic_Similarity'] for r in results])
        
        print(f"Средний BLEU: {avg_bleu:.4f}")
        print(f"Средний ROUGE-L F1: {avg_rouge:.4f}")
        print(f"Среднее семантическое сходство: {avg_sim:.4f}")

if __name__ == "__main__":
    run_benchmark()