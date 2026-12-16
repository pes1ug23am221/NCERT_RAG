# Extraction Check — pypdf vs PyMuPDF vs pymupdf4llm

Milestone 2 gate artifact. Compares text extraction on formula-heavy NCERT pages and reports per-book empty/near-empty (scanned) page counts across all 76 PDFs (13,819 pages total; the corpus contains whole-book PDFs only — multi-part books such as 'Chemistry Part I/II' are separate metadata entries, i.e. the chapter-split cases).

Definitions: **empty** = 0 non-whitespace chars; **near-empty** = <40 non-whitespace chars (typical of scanned/image-only pages).

## 1. Formula-heavy page sample (20 pages)

| # | book_id | pdf_idx | why | pypdf chars | pymupdf chars | 4llm chars | '=' count pypdf/pymupdf/4llm |
|---|---------|---------|-----|-------------|----------------|------------|--------------------------------|
| 1 | ncert_class12_physics_physics_part_i | 193 | eval s09 | 2226 | 3734 | 502 | 6/6/0 |
| 2 | ncert_class11_physics_physics_part_i | 88 | eval s10 | 2952 | 4412 | 461 | 17/17/1 |
| 3 | ncert_class12_chemistry_chemistry_i | 16 | eval s11 | 2227 | 2895 | 710 | 6/6/0 |
| 4 | ncert_class11_chemistry_chemistry_part_ii | 92 | eval s12 | 1593 | 2467 | 275 | 7/7/4 |
| 5 | ncert_class12_physics_physics_part_ii | 63 | eval s13 | 1708 | 3172 | 573 | 10/10/0 |
| 6 | ncert_class12_physics_physics_part_ii | 100 | eval t07 | 2682 | 3141 | 59 | 7/7/0 |
| 7 | ncert_class11_chemistry_chemistry_part_i | 165 | eval t08 | 2575 | 4008 | 1784 | 14/14/11 |
| 8 | ncert_class11_physics_physics_part_ii | 72 | eval t09 | 3030 | 3848 | 182 | 4/4/0 |
| 9 | ncert_class11_physics_physics_part_i | 134 | math-dense score=83 | 3144 | 4612 | 849 | 34/34/16 |
| 10 | ncert_class11_physics_physics_part_i | 132 | math-dense score=74 | 2591 | 3538 | 275 | 27/27/4 |
| 11 | ncert_class11_physics_physics_part_ii | 21 | math-dense score=70 | 2506 | 4038 | 902 | 35/35/11 |
| 12 | ncert_class11_physics_physics_part_ii | 111 | math-dense score=69 | 3308 | 5506 | 873 | 15/15/6 |
| 13 | ncert_class11_physics_physics_part_i | 121 | math-dense score=67 | 3242 | 5095 | 220 | 26/26/3 |
| 14 | ncert_class11_chemistry_chemistry_part_i | 54 | math-dense score=66 | 2094 | 3504 | 84 | 28/28/0 |
| 15 | ncert_class11_physics_physics_part_ii | 116 | math-dense score=63 | 2881 | 4732 | 910 | 25/25/9 |
| 16 | ncert_class11_chemistry_chemistry_part_i | 208 | math-dense score=60 | 2771 | 4337 | 514 | 29/29/0 |
| 17 | ncert_class11_chemistry_chemistry_part_i | 209 | math-dense score=59 | 2948 | 4353 | 1302 | 35/35/21 |
| 18 | ncert_class12_physics_physics_part_i | 142 | math-dense score=57 | 1253 | 2491 | 71 | 24/24/0 |
| 19 | ncert_class12_physics_physics_part_i | 41 | math-dense score=56 | 2050 | 4058 | 133 | 18/18/0 |
| 20 | ncert_class11_chemistry_chemistry_part_ii | 65 | math-dense score=55 | 3066 | 4614 | 294 | 4/4/0 |

### Notes

- pymupdf4llm was run with `_use_layout=False` (rag path); the layout engine costs ~1-4 s/page and is impractical for a 13.8k-page corpus pass.
- pypdf is the extractor the existing index was built with; PyMuPDF `get_text(sort=True)` is the page-store extractor; pymupdf4llm emits markdown (headings, tables, LaTeX-ish formula spans).

## 2. Per-book empty / near-empty page counts (all 76 PDFs)

| book_id | pages | pypdf empty | pypdf near | pymupdf empty | pymupdf near |
|---------|-------|-------------|------------|----------------|----------------|
| ncert_class06_physical_education_and_well_being_khel_yatra | 232 | 0 | 0 | 0 | 5 |
| ncert_class06_science_curiosity | 272 | 0 | 0 | 0 | 7 |
| ncert_class06_social_science_exploring_society_india_and_beyond | 208 | 0 | 0 | 0 | 0 |
| ncert_class06_vocational_education_kaushal_bodh | 180 | 0 | 0 | 0 | 2 |
| ncert_class07_physical_education_and_well_being_khel_yatra | 262 | 24 | 0 | 0 | 3 | **(scanned-heavy)**
| ncert_class07_science_curiosity | 208 | 0 | 0 | 0 | 1 |
| ncert_class07_social_science_exploring_society_india_and_beyond_part_i | 294 | 1 | 0 | 0 | 3 |
| ncert_class07_social_science_exploring_society_india_and_beyond_part_ii | 228 | 0 | 0 | 0 | 1 |
| ncert_class07_vocational_education_kaushal_bodh | 185 | 0 | 0 | 0 | 1 |
| ncert_class08_physical_education_and_well_being_khel_yatra | 258 | 32 | 0 | 0 | 1 | **(scanned-heavy)**
| ncert_class08_science_curiosity | 248 | 0 | 0 | 0 | 1 |
| ncert_class08_science_science | 196 | 0 | 3 | 0 | 3 |
| ncert_class08_social_science_exploring_society_india_and_beyond_part_i | 216 | 0 | 0 | 0 | 3 |
| ncert_class08_social_science_exploring_society_india_and_beyond_part_ii | 267 | 0 | 0 | 1 | 0 |
| ncert_class08_social_science_our_pasts_iii | 124 | 0 | 0 | 0 | 3 |
| ncert_class08_social_science_resource_and_development_geography_ | 64 | 0 | 1 | 0 | 4 |
| ncert_class08_social_science_social_and_political_life | 128 | 0 | 3 | 0 | 3 |
| ncert_class08_vocational_education_kaushal_bodh | 186 | 0 | 0 | 0 | 1 |
| ncert_class09_physical_education_and_well_being_khel_praveen | 232 | 0 | 0 | 1 | 1 |
| ncert_class09_science_exploration | 292 | 0 | 0 | 2 | 1 |
| ncert_class09_skill_education_kaushal_vikas | 244 | 0 | 0 | 5 | 3 |
| ncert_class09_social_science_understanding_society_india_and_beyond_part_i | 244 | 3 | 0 | 1 | 1 |
| ncert_class10_health_and_physical_education_health_and_physical_education | 160 | 0 | 0 | 0 | 1 |
| ncert_class10_science_science | 229 | 4 | 1 | 0 | 1 |
| ncert_class10_social_science_contemporary_india | 95 | 0 | 2 | 0 | 2 |
| ncert_class10_social_science_democratic_politics | 88 | 0 | 0 | 0 | 2 |
| ncert_class10_social_science_india_and_the_contemporary_world_ii | 140 | 0 | 4 | 0 | 4 |
| ncert_class10_social_science_understanding_economic_development | 104 | 0 | 1 | 0 | 1 |
| ncert_class11_biology_biology | 264 | 2 | 3 | 0 | 3 |
| ncert_class11_biotechnology_biotechnology | 328 | 0 | 0 | 0 | 2 |
| ncert_class11_business_studies_business_studies | 292 | 0 | 0 | 0 | 3 |
| ncert_class11_chemistry_chemistry_part_i | 232 | 0 | 0 | 0 | 2 |
| ncert_class11_chemistry_chemistry_part_ii | 103 | 0 | 1 | 0 | 0 |
| ncert_class11_computer_science_computer_science | 264 | 0 | 0 | 0 | 4 |
| ncert_class11_economics_indian_economic_development | 166 | 0 | 1 | 0 | 1 |
| ncert_class11_geography_fundamental_of_physical_geography | 130 | 0 | 1 | 0 | 1 |
| ncert_class11_geography_india_physical_environment | 84 | 0 | 3 | 0 | 3 |
| ncert_class11_geography_pratical_work_in_geography | 104 | 0 | 4 | 0 | 4 |
| ncert_class11_health_and_physical_education_health_and_physical_education | 348 | 0 | 0 | 0 | 1 |
| ncert_class11_history_themes_in_world_history | 200 | 0 | 3 | 0 | 2 |
| ncert_class11_home_science_human_ecology_and_family_sciences_part_i | 164 | 0 | 0 | 0 | 1 |
| ncert_class11_home_science_human_ecology_and_family_sciences_part_ii | 84 | 0 | 0 | 0 | 1 |
| ncert_class11_informatics_practices_informatics_practices | 184 | 0 | 0 | 0 | 1 |
| ncert_class11_knowledge_traditions_practices_of_india_knowledge_traditions_practices_of_india | 184 | 0 | 0 | 0 | 2 |
| ncert_class11_physics_physics_part_i | 159 | 0 | 2 | 0 | 2 |
| ncert_class11_physics_physics_part_ii | 149 | 0 | 0 | 0 | 2 |
| ncert_class11_political_science_india_constitution_at_work | 256 | 0 | 2 | 0 | 1 |
| ncert_class11_political_science_political_theory | 140 | 0 | 3 | 0 | 2 |
| ncert_class11_psychology_introduction_to_psychology | 153 | 0 | 1 | 0 | 1 |
| ncert_class11_sociology_introducing_sociology | 112 | 0 | 1 | 0 | 1 |
| ncert_class11_sociology_understanding_society | 116 | 0 | 3 | 0 | 3 |
| ncert_class12_biology_biology | 240 | 16 | 2 | 0 | 2 | **(scanned-heavy)**
| ncert_class12_biotechnology_biotechnology | 356 | 0 | 0 | 0 | 4 |
| ncert_class12_business_studies_business_studies_i | 224 | 0 | 0 | 0 | 4 |
| ncert_class12_business_studies_business_studies_ii | 100 | 0 | 0 | 1 | 0 |
| ncert_class12_chemistry_chemistry_i | 154 | 0 | 3 | 0 | 3 |
| ncert_class12_chemistry_chemistry_ii | 158 | 0 | 2 | 0 | 2 |
| ncert_class12_computer_science_computer_science | 260 | 0 | 0 | 0 | 2 |
| ncert_class12_economics_introductory_macroeconomics | 109 | 0 | 1 | 0 | 1 |
| ncert_class12_economics_introductory_microeconomics | 97 | 0 | 1 | 0 | 1 |
| ncert_class12_geography_fundamentals_of_human_geography | 86 | 0 | 2 | 0 | 2 |
| ncert_class12_geography_india_people_and_economy | 115 | 0 | 2 | 0 | 2 |
| ncert_class12_geography_practical_work_in_geography_part_ii | 76 | 0 | 2 | 0 | 2 |
| ncert_class12_history_themes_in_indian_history_i | 128 | 0 | 1 | 0 | 1 |
| ncert_class12_history_themes_in_indian_history_ii | 128 | 0 | 2 | 0 | 2 |
| ncert_class12_history_themes_in_indian_history_iii | 132 | 0 | 1 | 0 | 1 |
| ncert_class12_home_science_human_ecology_and_family_sciences_part_i | 176 | 0 | 0 | 0 | 1 |
| ncert_class12_home_science_human_ecology_and_family_sciences_part_ii | 160 | 0 | 0 | 0 | 3 |
| ncert_class12_informatics_practices_informatics_practices | 220 | 0 | 0 | 0 | 3 |
| ncert_class12_physics_physics_part_i | 230 | 0 | 2 | 0 | 2 |
| ncert_class12_physics_physics_part_ii | 141 | 3 | 2 | 3 | 1 |
| ncert_class12_political_science_contemporary_world_politics | 126 | 2 | 1 | 2 | 1 |
| ncert_class12_political_science_politics_in_india_since_independence | 172 | 0 | 0 | 0 | 2 |
| ncert_class12_psychology_psychology | 147 | 0 | 2 | 0 | 2 |
| ncert_class12_sociology_indian_society | 142 | 0 | 0 | 0 | 5 |
| ncert_class12_sociology_social_change_and_development_in_india | 142 | 0 | 0 | 0 | 6 |
| **TOTAL** | **13819** | **87** | **69** | **16** | **157** | |

Corpus totals: pypdf empty=87, near-empty=69 (156 problem pages); pymupdf empty=16, near-empty=157 (173 problem pages).
