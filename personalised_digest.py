import os
import glob
import pandas as pd
from newspaper import Article

def get_latest_news_csv():
    files = glob.glob("news_with_categories_*.csv")
    if not files:
        print("No news_with_categories_*.csv files found.")
        return None
    latest_file = max(files, key=os.path.getctime)
    return latest_file

def prompt_user_for_categories():
    latest_file = get_latest_news_csv()
    if not latest_file:
        return []
    df = pd.read_csv(latest_file)
    # Extract all unique categories (handle multi-category entries)
    all_cats = set()
    for entry in df['predicted_category'].dropna():
        for cat in str(entry).split(','):
            all_cats.add(cat.strip())
    all_cats = sorted(all_cats)
    print("Available categories:")
    for cat in all_cats:
        print(f"- {cat}")
    print("\nEnter your categories of interest (comma-separated):")
    user_input = input().strip()
    selected = [cat.strip() for cat in user_input.split(',') if cat.strip() in all_cats]
    print(f"\nYou selected: {selected}")
    return selected

def select_articles_by_category(selected_categories, csv_path=None):
    """
    Returns up to 2 articles per selected category, prioritizing articles that match multiple selected categories.
    If csv_path is None, uses the latest news_with_categories_*.csv.
    Returns: dict {category: [row_dict, ...]}
    """
    if csv_path is None:
        csv_path = get_latest_news_csv()
    if not csv_path:
        print("No news file found.")
        return {}

    df = pd.read_csv(csv_path)
    # Ensure no duplicate articles by link
    df = df.drop_duplicates(subset='link')
    # For easier matching, create a set of categories for each article
    df['category_set'] = df['predicted_category'].apply(lambda x: set(str(x).split(',')) if pd.notnull(x) else set())

    # Find articles that match any of the selected categories
    results = {cat: [] for cat in selected_categories}
    used_links = set()

    # First, prioritize articles that match multiple selected categories
    for _, row in df.iterrows():
        overlap = set(selected_categories) & row['category_set']
        if len(overlap) > 1 and row['link'] not in used_links:
            for cat in overlap:
                if len(results[cat]) < 2:
                    results[cat].append(row.to_dict())
            used_links.add(row['link'])

    # Then, fill up to 2 per category with single-category matches
    for cat in selected_categories:
        if len(results[cat]) < 2:
            for _, row in df.iterrows():
                if cat in row['category_set'] and row['link'] not in used_links:
                    results[cat].append(row.to_dict())
                    used_links.add(row['link'])
                if len(results[cat]) == 2:
                    break

    return results

def fetch_article_text(url):
    """
    Fetches and returns the main text content of a news article from a URL.
    Returns an empty string if fetching fails.
    """
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text
    except Exception as e:
        print(f"Failed to fetch article from {url}: {e}")
        return ""

def fetch_articles_texts(article_dicts):
    """
    Given a list of article dicts (with 'link' key), returns a dict {link: text}.
    """
    texts = {}
    for art in article_dicts:
        url = art['link']
        texts[url] = fetch_article_text(url)
    return texts

if __name__ == "__main__":
    # Step 1: Prompt user for categories
    selected = prompt_user_for_categories()
    # selected = ['TECH', 'POLITICS']
    # Step 2: Fetch articles for those categories
    if selected:
        articles = select_articles_by_category(selected)
        for cat, arts in articles.items():
            print(f"\nCategory: {cat}")
            for art in arts:
                print(f"- {art['title']} ({art['link']}) | Categories: {art['predicted_category']}")
        # Step 3: Fetch article texts for all selected articles
        all_article_dicts = [art for arts in articles.values() for art in arts]
        print("\nFetching article texts...")
        texts = fetch_articles_texts(all_article_dicts)
        for url, text in texts.items():
            print(f"\nURL: {url}\nText (first 300 chars): {text[:300]}\n{'-'*40}") 