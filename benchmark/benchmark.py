import os
import numpy as np
import nltk
from openai import OpenAI
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

openrouter_api_key = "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"
model_name = "openai/gpt-oss-20b"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

# Инициализация модели для семантического сходства (мультиязычная, отлично понимает русский)
print("Загрузка модели эмбеддингов для оценки смысла...")
embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
print("Модель загружена.\n")

# Наш тестовый датасет (Запрос -> Ожидаемый идеальный ответ)
DATASET = [
    {
        "query": "В каком году человек впервые полетел в космос?",
        "expected": "Человек впервые полетел в космос 12 апреля 1961 года."
    },
    {
        "query": "Что такое фотосинтез?",
        "expected": "Фотосинтез — это процесс, при котором растения под воздействием солнечного света преобразуют углекислый газ и воду в органические вещества и кислород."
    },
    {
        "query": "Назови столицу Австралии.",
        "expected": "Столицей Австралии является город Канберра."
    }
]

def generate_answer(query: str) -> str:
    """Получает ответ от модели через OpenRouter."""
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Ты полезный ассистент. Отвечай умеренно кратко и по делу на русском языке."},
                {"role": "user", "content": query}
            ],
            temperature=0.1, # Низкая температура для более детерминированных ответов
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Ошибка при обращении к API: {e}")
        return ""

def calculate_metrics(expected: str, generated: str) -> dict:
    """Вычисляет BLEU, ROUGE и семантическое сходство."""
    metrics = {}
    
    # 1. BLEU Score
    expected_tokens = nltk.word_tokenize(expected.lower(), language="russian")
    generated_tokens = nltk.word_tokenize(generated.lower(), language="russian")
    # Используем веса для 1-грамм и 2-грамм, так как ответы могут быть короткими
    bleu = nltk.translate.bleu_score.sentence_bleu([expected_tokens], generated_tokens, weights=(0.5, 0.5, 0, 0))
    metrics['BLEU'] = round(bleu, 4)
    
    # 2. ROUGE-L Score
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    rouge_scores = scorer.score(expected.lower(), generated.lower())
    metrics['ROUGE-L_f1'] = round(rouge_scores['rougeL'].fmeasure, 4)
    
    # 3. Semantic Similarity (Косинусное сходство эмбеддингов)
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
        
    # Агрегация результатов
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