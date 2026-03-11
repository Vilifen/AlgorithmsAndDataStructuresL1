import time
import random
import matplotlib.pyplot as plt
import numpy as np
import os


class SubstringSearch:

    @staticmethod
    def naive_search(text, pattern):
        n, m = len(text), len(pattern)
        if m == 0 or n < m:
            return [], 0

        comparisons = 0
        positions = []

        for i in range(n - m + 1):
            j = 0
            while j < m and text[i + j] == pattern[j]:
                comparisons += 1
                j += 1
            if j == m:
                positions.append(i)
            if j < m:
                comparisons += 1

        return positions, comparisons

    @staticmethod
    def compute_prefix_function(pattern):
        m = len(pattern)
        pi = [0] * m
        k = 0

        for i in range(1, m):
            while k > 0 and pattern[k] != pattern[i]:
                k = pi[k - 1]
            if pattern[k] == pattern[i]:
                k += 1
            pi[i] = k

        return pi

    @staticmethod
    def kmp_search(text, pattern):
        n, m = len(text), len(pattern)
        if m == 0 or n < m:
            return [], 0

        pi = SubstringSearch.compute_prefix_function(pattern)
        positions = []
        comparisons = 0
        q = 0

        for i in range(n):
            while q > 0 and pattern[q] != text[i]:
                comparisons += 1
                q = pi[q - 1]
            if pattern[q] == text[i]:
                comparisons += 1
                q += 1
            if q == m:
                positions.append(i - m + 1)
                q = pi[q - 1]

        return positions, comparisons

    @staticmethod
    def rabin_karp_search(text, pattern, prime=101):
        n, m = len(text), len(pattern)
        if m == 0 or n < m:
            return [], 0

        d = 256
        h = pow(d, m - 1) % prime
        p_hash = 0
        t_hash = 0
        comparisons = 0
        positions = []

        for i in range(m):
            p_hash = (d * p_hash + ord(pattern[i])) % prime
            t_hash = (d * t_hash + ord(text[i])) % prime

        for i in range(n - m + 1):
            if p_hash == t_hash:
                match = True
                for j in range(m):
                    comparisons += 1
                    if text[i + j] != pattern[j]:
                        match = False
                        break
                if match:
                    positions.append(i)

            if i < n - m:
                t_hash = (d * (t_hash - ord(text[i]) * h) + ord(text[i + m])) % prime
                if t_hash < 0:
                    t_hash += prime

        return positions, comparisons


def generate_best_case(text_length, pattern_length):
    alphabet = [chr(ord('a') + i) for i in range(26)]
    text = ''.join(random.choice(alphabet[1:]) for _ in range(text_length))
    pattern = alphabet[0] + ''.join(random.choice(alphabet) for _ in range(pattern_length - 1))
    return text, pattern


def generate_worst_case(text_length, pattern_length):
    char = 'a'
    text = char * text_length
    pattern = char * (pattern_length - 1) + 'b'
    return text, pattern


def generate_random_data(text_length, pattern_length, alphabet_size):
    if alphabet_size <= 26:
        alphabet = [chr(ord('a') + i) for i in range(alphabet_size)]
    else:
        alphabet = [chr(i) for i in range(32, 32 + min(alphabet_size, 95))]

    text = ''.join(random.choice(alphabet) for _ in range(text_length))
    pattern = ''.join(random.choice(alphabet) for _ in range(pattern_length))

    return text, pattern


def read_real_text():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, "text.txt")

    if not os.path.exists(file_path):
        return None

    try:
        encodings = ['utf-8', 'cp1251', 'latin-1', 'ascii']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as file:
                    return file.read()
            except UnicodeDecodeError:
                continue
            except Exception:
                continue
        return None
    except Exception:
        return None


def calculate_prefix_statistics(text, pattern):
    n, m = len(text), len(pattern)
    if m == 0 or n < m:
        return {'count': 0, 'total_length': 0, 'average_length': 0}

    total_prefix_length = 0
    prefix_count = 0

    for i in range(n - m + 1):
        common_length = 0
        for j in range(m):
            if text[i + j] == pattern[j]:
                common_length += 1
            else:
                break
        if common_length > 0:
            prefix_count += 1
            total_prefix_length += common_length

    avg_prefix_length = total_prefix_length / prefix_count if prefix_count > 0 else 0

    return {
        'count': prefix_count,
        'total_length': total_prefix_length,
        'average_length': avg_prefix_length
    }


def run_experiment_with_pattern(generator_func, text_lengths, pattern, repeats=3, fixed_text=None):
    results = {
        'text_lengths': [],
        'naive_times': [],
        'kmp_times': [],
        'rabin_karp_times': [],
        'naive_comparisons': [],
        'kmp_comparisons': [],
        'rabin_karp_comparisons': [],
        'prefix_stats': []
    }

    pattern_length = len(pattern)

    for text_length in text_lengths:
        if text_length < pattern_length:
            continue

        naive_time_total = 0
        kmp_time_total = 0
        rk_time_total = 0
        naive_comp_total = 0
        kmp_comp_total = 0
        rk_comp_total = 0

        prefix_counts = []
        prefix_totals = []
        prefix_avgs = []

        for rep in range(repeats):
            if fixed_text is not None:
                text = fixed_text[:text_length]
            else:
                text, _ = generator_func(text_length, pattern_length)

            start = time.perf_counter()
            _, naive_comp = SubstringSearch.naive_search(text, pattern)
            naive_time_total += time.perf_counter() - start
            naive_comp_total += naive_comp

            start = time.perf_counter()
            _, kmp_comp = SubstringSearch.kmp_search(text, pattern)
            kmp_time_total += time.perf_counter() - start
            kmp_comp_total += kmp_comp

            start = time.perf_counter()
            _, rk_comp = SubstringSearch.rabin_karp_search(text, pattern)
            rk_time_total += time.perf_counter() - start
            rk_comp_total += rk_comp

            stat = calculate_prefix_statistics(text, pattern)
            prefix_counts.append(stat['count'])
            prefix_totals.append(stat['total_length'])
            prefix_avgs.append(stat['average_length'])

        results['text_lengths'].append(text_length)
        results['naive_times'].append(naive_time_total / repeats)
        results['kmp_times'].append(kmp_time_total / repeats)
        results['rabin_karp_times'].append(rk_time_total / repeats)
        results['naive_comparisons'].append(naive_comp_total / repeats)
        results['kmp_comparisons'].append(kmp_comp_total / repeats)
        results['rabin_karp_comparisons'].append(rk_comp_total / repeats)

        results['prefix_stats'].append({
            'count': sum(prefix_counts) / repeats,
            'total_length': sum(prefix_totals) / repeats,
            'average_length': sum(prefix_avgs) / repeats
        })

        print(f"  Длина текста {text_length}: выполнено")

    return results


def run_experiment_random(generator_func, text_lengths, pattern_ratio=0.1, repeats=3):
    results = {
        'text_lengths': text_lengths,
        'naive_times': [],
        'kmp_times': [],
        'rabin_karp_times': [],
        'naive_comparisons': [],
        'kmp_comparisons': [],
        'rabin_karp_comparisons': [],
        'prefix_stats': []
    }

    for text_length in text_lengths:
        pattern_length = max(1, int(text_length * pattern_ratio))

        naive_time_total = 0
        kmp_time_total = 0
        rk_time_total = 0
        naive_comp_total = 0
        kmp_comp_total = 0
        rk_comp_total = 0

        prefix_counts = []
        prefix_totals = []
        prefix_avgs = []

        for rep in range(repeats):
            text, pattern = generator_func(text_length, pattern_length)

            start = time.perf_counter()
            _, naive_comp = SubstringSearch.naive_search(text, pattern)
            naive_time_total += time.perf_counter() - start
            naive_comp_total += naive_comp

            start = time.perf_counter()
            _, kmp_comp = SubstringSearch.kmp_search(text, pattern)
            kmp_time_total += time.perf_counter() - start
            kmp_comp_total += kmp_comp

            start = time.perf_counter()
            _, rk_comp = SubstringSearch.rabin_karp_search(text, pattern)
            rk_time_total += time.perf_counter() - start
            rk_comp_total += rk_comp

            stat = calculate_prefix_statistics(text, pattern)
            prefix_counts.append(stat['count'])
            prefix_totals.append(stat['total_length'])
            prefix_avgs.append(stat['average_length'])

        results['naive_times'].append(naive_time_total / repeats)
        results['kmp_times'].append(kmp_time_total / repeats)
        results['rabin_karp_times'].append(rk_time_total / repeats)
        results['naive_comparisons'].append(naive_comp_total / repeats)
        results['kmp_comparisons'].append(kmp_comp_total / repeats)
        results['rabin_karp_comparisons'].append(rk_comp_total / repeats)

        results['prefix_stats'].append({
            'count': sum(prefix_counts) / repeats,
            'total_length': sum(prefix_totals) / repeats,
            'average_length': sum(prefix_avgs) / repeats
        })

        print(f"  Длина {text_length}: выполнено")

    return results


def plot_single_graph(results, title):
    """Построение одного графика"""
    if not results['text_lengths']:
        print("Нет данных для построения графика")
        return

    plt.figure(figsize=(10, 6))

    text_lengths = results['text_lengths']

    plt.plot(text_lengths, results['naive_times'], 'o-', color='red',
             label='Наивный алгоритм', linewidth=2, markersize=8)
    plt.plot(text_lengths, results['kmp_times'], 's-', color='blue',
             label='Алгоритм КМП', linewidth=2, markersize=8)
    plt.plot(text_lengths, results['rabin_karp_times'], '^-', color='green',
             label='Алгоритм Рабина-Карпа', linewidth=2, markersize=8)

    plt.xlabel('Длина текста (символы)', fontsize=12)
    plt.ylabel('Время выполнения (секунды)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_two_graphs(best_results, worst_results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(best_results['text_lengths'], best_results['naive_times'], 'o-',
             color='red', label='Наивный', linewidth=2, markersize=8)
    ax1.plot(best_results['text_lengths'], best_results['kmp_times'], 's-',
             color='blue', label='КМП', linewidth=2, markersize=8)
    ax1.plot(best_results['text_lengths'], best_results['rabin_karp_times'], '^-',
             color='green', label='Рабин-Карп', linewidth=2, markersize=8)
    ax1.set_xlabel('Длина текста', fontsize=11)
    ax1.set_ylabel('Время (сек)', fontsize=11)
    ax1.set_title('Лучший случай', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.plot(worst_results['text_lengths'], worst_results['naive_times'], 'o-',
             color='red', label='Наивный', linewidth=2, markersize=8)
    ax2.plot(worst_results['text_lengths'], worst_results['kmp_times'], 's-',
             color='blue', label='КМП', linewidth=2, markersize=8)
    ax2.plot(worst_results['text_lengths'], worst_results['rabin_karp_times'], '^-',
             color='green', label='Рабин-Карп', linewidth=2, markersize=8)
    ax2.set_xlabel('Длина текста', fontsize=11)
    ax2.set_ylabel('Время (сек)', fontsize=11)
    ax2.set_title('Худший случай', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Сравнение алгоритмов: искусственные данные', fontsize=14)
    plt.tight_layout()
    plt.show()


def print_table(results, data_type_name):
    if not results['text_lengths']:
        print(f"\nНет данных для {data_type_name}")
        return

    print(f"\n{'=' * 100}")
    print(f"РЕЗУЛЬТАТЫ: {data_type_name}")
    print('=' * 100)

    print("\n{:<8} {:<15} {:<15} {:<15} {:<15} {:<15} {:<20}".format(
        "Длина", "Время Naive", "Время KMP", "Время RK",
        "Сравн. Naive", "Сравн. KMP", "Префиксы (кол/ср.дл)"))
    print("-" * 110)

    for i, length in enumerate(results['text_lengths']):
        stat = results['prefix_stats'][i]
        print("{:<8} {:<15.6f} {:<15.6f} {:<15.6f} {:<15.0f} {:<15.0f} {:<10.0f}/{:<5.2f}".format(
            length,
            results['naive_times'][i],
            results['kmp_times'][i],
            results['rabin_karp_times'][i],
            results['naive_comparisons'][i],
            results['kmp_comparisons'][i],
            stat['count'],
            stat['average_length']
        ))


def create_test_text():
    return """The quick brown fox jumps over the lazy dog. This is a sample text for testing substring search algorithms. 
We need to have enough text to perform meaningful experiments. The quick brown fox jumps over the lazy dog repeatedly.
Python is a powerful programming language. Substring search is a fundamental problem in computer science.
The Knuth-Morris-Pratt algorithm is efficient. Rabin-Karp uses hashing. The naive algorithm is simple but slow for large texts.
""" * 50


def main():
    print("=" * 60)
    print("СРАВНЕНИЕ АЛГОРИТМОВ ПОИСКА ПОДСТРОКИ")
    print("=" * 60)

    text_lengths = [100, 500, 1000, 2000, 3000, 5000]
    pattern_ratio = 0.1

    while True:
        print("\n" + "=" * 60)
        print("ВЫБЕРИТЕ ТИП ВХОДНЫХ ДАННЫХ:")
        print("=" * 60)
        print("1. Искусственные данные")
        print("2. Случайные данные")
        print("3. Поиск в реальном тексте")
        print("0. Выход")

        choice = input("\nВаш выбор (0-3): ").strip()

        if choice == '0':
            print("\nПрограмма завершена.")
            break

        elif choice == '1':
            print("\n" + "=" * 60)
            print("ИСКУССТВЕННЫЕ ДАННЫЕ")
            print("=" * 60)

            print("\n--- ЛУЧШИЙ СЛУЧАЙ ---")
            best_results = run_experiment_random(generate_best_case, text_lengths, pattern_ratio)
            print_table(best_results, "Лучший случай")

            print("\n--- ХУДШИЙ СЛУЧАЙ ---")
            worst_results = run_experiment_random(generate_worst_case, text_lengths, pattern_ratio)
            print_table(worst_results, "Худший случай")

            plot_two_graphs(best_results, worst_results)

        elif choice == '2':
            print("\n" + "=" * 60)
            print("СЛУЧАЙНЫЕ ДАННЫЕ")
            print("=" * 60)

            print("\n--- МАЛЕНЬКИЙ АЛФАВИТ (5-10 букв) ---")
            small_results = run_experiment_random(
                lambda tl, pl: generate_random_data(tl, pl, random.randint(5, 10)),
                text_lengths[:4],
                pattern_ratio
            )
            print_table(small_results, "Случайные (маленький алфавит)")
            plot_single_graph(small_results, "Случайные данные (маленький алфавит)")

            print("\n--- БОЛЬШОЙ АЛФАВИТ (50 символов) ---")
            large_results = run_experiment_random(
                lambda tl, pl: generate_random_data(tl, pl, 50),
                text_lengths,
                pattern_ratio
            )
            print_table(large_results, "Случайные (большой алфавит)")
            plot_single_graph(large_results, "Случайные данные (большой алфавит)")

        elif choice == '3':
            print("\n" + "=" * 60)
            print("ПОИСК В РЕАЛЬНОМ ТЕКСТЕ")
            print("=" * 60)

            full_text = read_real_text()

            if full_text is None:
                print("\nФайл text.txt не найден. Использую тестовый текст.")
                full_text = create_test_text()

            pattern = input("\nВведите подстроку для поиска: ").strip()

            if not pattern:
                pattern = "the"

            positions, _ = SubstringSearch.naive_search(full_text, pattern)

            if positions:
                print(f"\nСлово '{pattern}' найдено в тексте!")
            else:
                print(f"\nСлово '{pattern}' не найдено в тексте")

            real_lengths = [l for l in text_lengths if l > len(pattern)]

            if not real_lengths:
                real_lengths = [
                    len(pattern) + 100,
                    len(pattern) + 500,
                    len(pattern) + 1000,
                    len(pattern) + 2000
                ]
                real_lengths = [l for l in real_lengths if l <= len(full_text)]

            print(f"\nВыполняется эксперимент...")
            real_results = run_experiment_with_pattern(
                None, real_lengths, pattern, repeats=3, fixed_text=full_text
            )

            if real_results['text_lengths']:
                plot_title = f"Поиск '{pattern}' в файле text.txt"
                print_table(real_results, f"Реальный текст (поиск '{pattern}')")
                plot_single_graph(real_results, plot_title)

        else:
            print("\nОшибка: неверный выбор.")

        input("\nНажмите Enter для продолжения...")


if __name__ == "__main__":
    main()