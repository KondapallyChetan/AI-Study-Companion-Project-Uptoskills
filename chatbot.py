import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load a pre-trained NLP model
nlp = spacy.load("en_core_web_sm")

# Predefined domain keywords
domain_keywords = {
    "Data Science": ["python", "machine learning", "tensorflow", "data analysis", "deep learning"],
    "Web Development": ["html", "css", "javascript", "react", "nodejs"],
    "Marketing": ["SEO", "social media", "ads", "branding", "google analytics"]
}

# Sample resumes
resumes = [
    {"name": "Alice", "content": "Experienced data scientist with expertise in Python, Machine Learning, and Data Analysis."},
    {"name": "Bob", "content": "Full-stack developer with knowledge in JavaScript, React, and Node.js."},
    {"name": "Charlie", "content": "Digital marketer specializing in SEO, branding, and Google Analytics."}
]

# Function to extract skills from the resume text
def extract_skills(resume_content):
    resume_doc = nlp(resume_content.lower())
    skills = [token.text for token in resume_doc if token.pos_ == "NOUN"]
    return skills

# Function to calculate resume match based on domain
def match_resume_to_domain(resume, domain):
    domain_skills = domain_keywords[domain]
    
    # Extract skills from the resume
    resume_skills = extract_skills(resume['content'])
    
    # Compute cosine similarity between domain keywords and resume skills
    vectorizer = CountVectorizer().fit_transform([ ' '.join(domain_skills), ' '.join(resume_skills) ])
    cosine_sim = cosine_similarity(vectorizer[0:1], vectorizer[1:2])
    
    return cosine_sim[0][0]

# Function to filter resumes based on domain
def filter_resumes_by_domain(domain):
    filtered_resumes = []
    
    for resume in resumes:
        match_score = match_resume_to_domain(resume, domain)
        if match_score > 0.2:  # Threshold for matching
            filtered_resumes.append({"name": resume["name"], "match_score": match_score})
    
    return filtered_resumes

# Example Interaction
domain = "Data Science"  # User input domain
matching_resumes = filter_resumes_by_domain(domain)

print(f"Resumes matching the domain '{domain}':")
for resume in matching_resumes:
    print(f"- {resume['name']} (Match Score: {resume['match_score']:.2f})")
