#!/usr/bin/env python3
"""
Test script for the updated sentence generator functionality.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from utils.sentence_generator import SentenceGenerator

def test_sentence_generator():
    """Test the sentence generator with various inputs"""

    sg = SentenceGenerator()

    # Test cases
    test_cases = [
        # Letter sequences that should form words
        (['I', 'N', 'E', 'E', 'D'], "I need"),
        (['I', 'N', 'E', 'E', 'D', 'W'], "I need w"),
        (['I', 'N', 'E', 'E', 'D', 'W', 'A', 'T', 'E', 'R'], "I need water"),
        (['H', 'E', 'L', 'L', 'O'], "HELLO"),
        (['W', 'A', 'T', 'E', 'R'], "WATER"),
        (['H', 'E', 'L', 'P'], "HELP"),

        # Mixed sequences
        (['I', 'NEED', 'WATER'], "I need water"),
        (['PLEASE', 'HELP', 'ME'], "Please help me"),

        # Emergency cases
        (['HELP'], "🚨 EMERGENCY! Help needed immediately! 🚨"),
        (['FIRE'], "🚨 EMERGENCY! Fire or medical emergency detected! 🚨"),
    ]

    print("Testing Sentence Generator:")
    print("=" * 50)

    for i, (input_sequence, expected) in enumerate(test_cases, 1):
        result = sg.generate_sentence(input_sequence)
        status = "✓" if expected.lower() in result.lower() else "✗"
        print(f"Test {i}: {status}")
        print(f"  Input: {input_sequence}")
        print(f"  Expected: {expected}")
        print(f"  Got: {result}")
        print()

    # Test word suggestions
    print("Testing Word Suggestions:")
    print("=" * 30)

    suggestion_tests = [
        (['I'], ['NEED', 'WANT', 'AM', 'HAVE']),
        (['I', 'N', 'E', 'E', 'D'], ['WATER', 'HELP', 'DOCTOR']),  # Should suggest completions for "NEED"
        (['H'], ['HELLO', 'HAT', 'HARM']),  # Should suggest words starting with H
    ]

    for i, (input_sequence, expected_keywords) in enumerate(suggestion_tests, 1):
        suggestions = sg.get_enhanced_word_suggestions(input_sequence, 5)
        print(f"Suggestion Test {i}:")
        print(f"  Input: {input_sequence}")
        print(f"  Suggestions: {suggestions}")

        # Check if any expected keywords are in suggestions
        found = any(keyword in suggestions for keyword in expected_keywords)
        status = "✓" if found else "✗"
        print(f"  Status: {status} (found expected keywords)")
        print()

if __name__ == "__main__":
    test_sentence_generator()
