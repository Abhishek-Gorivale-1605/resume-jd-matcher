"""
test_llm_analysis.py
---------------------
Tests the full pipeline: embeddings find the weak matches, then the LLM
explains them and suggests fixes. This is basically what the final API
endpoint will do internally.

Run with: python test_llm_analysis.py
"""

from embeddings import compute_match_score
from llm_analysis import get_gap_analysis

sample_resume = """
Built a real-time collaborative code editor using React, Node.js, Socket.IO and MongoDB
Developed a REST API backend for an e-commerce platform with a wallet payment system
Skilled in Python, Java, JavaScript, React.js, Node.js, Express, MySQL, MongoDB, Git
Completed a frontend development internship focused on responsive UI components
Strong understanding of data structures and algorithms
"""

sample_jd = """
Looking for a backend developer with experience in building REST APIs
Must have strong Python programming skills
Experience with databases like MySQL or MongoDB is required
Familiarity with Docker and Kubernetes is a plus
Should be comfortable working in an agile team environment
Experience with cloud platforms like AWS is preferred
"""

if __name__ == "__main__":
    print("Step 1: Computing embedding similarity scores...")
    match_result = compute_match_score(sample_resume, sample_jd)
    print(f"Overall score: {match_result['overall_score']}%\n")

    print("Step 2: Sending weakest matches to Gemini for gap analysis...\n")
    analysis = get_gap_analysis(sample_resume, match_result["jd_chunk_scores"])

    print("=" * 70)
    for suggestion in analysis["suggestions"]:
        print(f"JD requirement: {suggestion['jd_requirement']}")
        print(f"Gap type: {suggestion['gap_type']}")
        print(f"Suggestion: {suggestion['suggestion']}")
        print("-" * 70)
