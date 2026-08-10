"""
test_embeddings.py
-------------------
Quick manual test -- not a formal unit test, just a way to SEE the
matching logic work before we build the API layer around it.

Run with: python test_embeddings.py
"""

from embeddings import compute_match_score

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
    result = compute_match_score(sample_resume, sample_jd)

    print(f"\nOVERALL MATCH SCORE: {result['overall_score']}%\n")
    print("JD requirements ranked from WEAKEST match to strongest:")
    print("-" * 70)
    for item in result["jd_chunk_scores"]:
        print(f"Similarity: {item['similarity']:.3f}")
        print(f"  JD needs:  {item['jd_requirement']}")
        print(f"  Best match in resume: {item['best_matching_resume_line']}")
        print("-" * 70)
