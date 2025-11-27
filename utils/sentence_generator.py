"""
Advanced Sentence Generation Module for Sign Language Recognition
Handles consistent and intelligent sentence formation from gesture sequences.
"""

import re
import time
from typing import List, Dict, Tuple
from collections import deque


class SentenceGenerator:
    """
    Advanced sentence generator that creates natural language from gesture sequences.
    """
    
    def __init__(self):
        # Timing configuration
        self.word_display_duration = 3.0  # Words stay visible for 3 seconds
        self.sentence_timeout = 8.0  # Complete sentence timeout
        self.last_gesture_time = time.time()
        
        # Gesture buffer for better sentence formation
        self.gesture_buffer = deque(maxlen=10)
        self.word_timestamps = {}
        
        # Define gesture patterns and their corresponding natural language
        self.patterns = {
            'greetings': {
                'hello': ['HELLO'],
                'good_morning': ['GOOD', 'MORNING'],
                'good_afternoon': ['GOOD', 'AFTERNOON'],
                'good_evening': ['GOOD', 'EVENING'],
                'good_night': ['GOOD', 'NIGHT']
            },
            'requests': {
                'i_need_water': ['I', 'NEED', 'WATER'],
                'i_need_help': ['I', 'NEED', 'HELP'],
                'i_need_doctor': ['I', 'NEED', 'DOCTOR'],
                'i_want_water': ['I', 'WANT', 'WATER'],
                'i_want_help': ['I', 'WANT', 'HELP'],
                'can_you_help': ['CAN', 'YOU', 'HELP'],
                'please_help': ['PLEASE', 'HELP']
            },
            'questions': {
                'where_is_toilet': ['WHERE', 'IS', 'TOILET'],
                'where_is_water': ['WHERE', 'IS', 'WATER'],
                'where_is_doctor': ['WHERE', 'IS', 'DOCTOR'],
                'how_are_you': ['HOW', 'ARE', 'YOU'],
                'what_time': ['WHAT', 'TIME'],
                'what_is_your_name': ['WHAT', 'IS', 'YOUR', 'NAME']
            },
            'emergency': {
                'emergency_help': ['EMERGENCY', 'HELP'],
                'call_police': ['CALL', 'POLICE'],
                'call_ambulance': ['CALL', 'AMBULANCE'],
                'fire_emergency': ['FIRE', 'EMERGENCY'],
                'medical_emergency': ['MEDICAL', 'EMERGENCY']
            },
            'gratitude': {
                'thank_you': ['THANK', 'YOU'],
                'thank_you_very_much': ['THANK', 'YOU', 'VERY', 'MUCH'],
                'thanks': ['THANKS']
            },
            'responses': {
                'yes': ['YES'],
                'no': ['NO'],
                'okay': ['OKAY', 'OK'],
                'good': ['GOOD'],
                'bad': ['BAD']
            }
        }
        
        # Natural language templates
        self.templates = {
            'greetings': {
                'hello': "Hello",
                'good_morning': "Good morning",
                'good_afternoon': "Good afternoon", 
                'good_evening': "Good evening",
                'good_night': "Good night"
            },
            'requests': {
                'i_need_water': "I need water",
                'i_need_help': "I need help",
                'i_need_doctor': "I need a doctor",
                'i_want_water': "I want water",
                'i_want_help': "I want help",
                'can_you_help': "Can you help me?",
                'please_help': "Please help me"
            },
            'questions': {
                'where_is_toilet': "Where is the toilet?",
                'where_is_water': "Where is water?",
                'where_is_doctor': "Where is the doctor?",
                'how_are_you': "How are you?",
                'what_time': "What time is it?",
                'what_is_your_name': "What is your name?"
            },
            'emergency': {
                'emergency_help': "🚨 EMERGENCY! I need help!",
                'call_police': "🚨 Call the police!",
                'call_ambulance': "🚨 Call an ambulance!",
                'fire_emergency': "🚨 Fire emergency!",
                'medical_emergency': "🚨 Medical emergency!"
            },
            'gratitude': {
                'thank_you': "Thank you",
                'thank_you_very_much': "Thank you very much",
                'thanks': "Thanks"
            },
            'responses': {
                'yes': "Yes",
                'no': "No",
                'okay': "Okay",
                'good': "Good",
                'bad': "Bad"
            }
        }
        
        # Enhanced word suggestions based on context and gesture relevance
        self.word_suggestions = {
            'HELLO': ['GOOD', 'MORNING', 'AFTERNOON', 'EVENING', 'HOW', 'ARE', 'YOU', 'NICE', 'TO', 'MEET'],
            'I': ['NEED', 'WANT', 'AM', 'HAVE', 'WANT', 'FEEL', 'THINK', 'KNOW', 'LIKE', 'LOVE', 'HATE'],
            'NEED': ['WATER', 'HELP', 'DOCTOR', 'FOOD', 'REST', 'MEDICINE', 'ASSISTANCE', 'SUPPORT', 'TOILET', 'BATHROOM'],
            'WANT': ['WATER', 'HELP', 'FOOD', 'TO', 'GO', 'SLEEP', 'EAT', 'DRINK', 'PLAY', 'WALK'],
            'WHERE': ['IS', 'ARE', 'THE', 'TOILET', 'WATER', 'DOCTOR', 'HOSPITAL', 'EXIT', 'ENTRANCE', 'BATHROOM'],
            'HOW': ['ARE', 'YOU', 'DOING', 'MUCH', 'OLD', 'FAR', 'LONG', 'MANY', 'BIG', 'SMALL'],
            'WHAT': ['IS', 'ARE', 'TIME', 'YOUR', 'NAME', 'THIS', 'THAT', 'MATTER', 'COLOR', 'DO'],
            'THANK': ['YOU', 'VERY', 'MUCH', 'SO', 'FOR', 'YOUR', 'HELP', 'VERY'],
            'GOOD': ['MORNING', 'AFTERNOON', 'EVENING', 'NIGHT', 'BYE', 'JOB', 'LUCK', 'DAY', 'NIGHT'],
            'WATER': ['PLEASE', 'THANK', 'YOU', 'MORE', 'NOW', 'COLD', 'HOT', 'CLEAN', 'DRINK'],
            'HELP': ['ME', 'PLEASE', 'NOW', 'EMERGENCY', 'I', 'NEED', 'URGENT', 'QUICK', 'YOU'],
            'EMERGENCY': ['HELP', 'CALL', 'POLICE', 'AMBULANCE', 'FIRE', 'URGENT', 'DANGER', 'ACCIDENT'],
            'FIRE': ['EMERGENCY', 'HELP', 'CALL', 'POLICE', 'SMOKE', 'HOT', 'BURNING', 'DANGER'],
            'POLICE': ['CALL', 'EMERGENCY', 'HELP', 'CRIME', 'THIEF', 'DANGER', 'SAFETY'],
            'AMBULANCE': ['CALL', 'EMERGENCY', 'HELP', 'DOCTOR', 'HOSPITAL', 'INJURY', 'MEDICAL'],
            'DOCTOR': ['NEED', 'CALL', 'HOSPITAL', 'MEDICINE', 'PAIN', 'SICK', 'INJURY', 'HELP'],
            'HOSPITAL': ['NEED', 'GO', 'DOCTOR', 'MEDICAL', 'EMERGENCY', 'AMBULANCE', 'HELP'],
            'ACCIDENT': ['HELP', 'EMERGENCY', 'AMBULANCE', 'POLICE', 'INJURY', 'DANGER'],
            'THIEF': ['CALL', 'POLICE', 'HELP', 'EMERGENCY', 'DANGER', 'STEAL', 'CRIME'],
            'PAIN': ['HAVE', 'FEEL', 'MEDICINE', 'DOCTOR', 'HOSPITAL', 'HELP', 'HURT'],
            'MEDICINE': ['NEED', 'WANT', 'DOCTOR', 'HOSPITAL', 'PAIN', 'SICK', 'TAKE'],
            'HURT': ['I', 'AM', 'INJURY', 'ACCIDENT', 'PAIN', 'DOCTOR', 'HELP', 'BAD'],
            'SICK': ['I', 'AM', 'FEEL', 'DOCTOR', 'HOSPITAL', 'MEDICINE', 'HELP', 'BAD'],
            'TIRED': ['I', 'AM', 'FEEL', 'SLEEP', 'REST', 'BED', 'VERY'],
            'HUNGRY': ['I', 'AM', 'FOOD', 'EAT', 'WANT', 'NEED', 'VERY'],
            'THIRSTY': ['I', 'AM', 'WATER', 'DRINK', 'WANT', 'NEED', 'VERY'],
            'YES': ['I', 'AGREE', 'CORRECT', 'RIGHT', 'OK', 'OKAY', 'THANK', 'YOU'],
            'NO': ['I', 'DON\'T', 'NOT', 'WRONG', 'DISAGREE', 'REFUSE', 'THANK', 'YOU'],
            'PLEASE': ['HELP', 'WATER', 'FOOD', 'COME', 'GO', 'WAIT', 'THANK', 'YOU', 'ME'],
            'SORRY': ['I', 'AM', 'APOLOGIZE', 'MISTAKE', 'WRONG', 'FORGIVE', 'VERY'],
            'EXCUSE': ['ME', 'PARDON', 'SORRY', 'PLEASE', 'MAY', 'I', 'THANK', 'YOU'],
            'WAIT': ['PLEASE', 'MOMENT', 'MINUTE', 'SECOND', 'STOP', 'HOLD', 'HERE'],
            'COME': ['HERE', 'PLEASE', 'WITH', 'ME', 'NOW', 'QUICK', 'FAST'],
            'GO': ['AWAY', 'HOME', 'THERE', 'BACK', 'OUTSIDE', 'INSIDE', 'NOW'],
            'STOP': ['NOW', 'PLEASE', 'DANGER', 'EMERGENCY', 'WAIT', 'HOLD', 'HERE'],
            'LIKE': ['YOU', 'THIS', 'THAT', 'FOOD', 'WATER', 'HELP', 'GOOD', 'VERY'],
            'LOVE': ['YOU', 'THIS', 'THAT', 'FOOD', 'HELP', 'GOOD', 'VERY', 'MUCH'],
            'HATE': ['THIS', 'THAT', 'BAD', 'NOT', 'GOOD', 'VERY', 'MUCH'],
            'EAT': ['FOOD', 'NOW', 'PLEASE', 'GOOD', 'DELICIOUS', 'TASTE'],
            'DRINK': ['WATER', 'NOW', 'PLEASE', 'GOOD', 'COLD', 'HOT'],
            'SLEEP': ['NOW', 'PLEASE', 'TIRED', 'BED', 'NIGHT', 'GOOD'],
            'PLAY': ['NOW', 'PLEASE', 'FUN', 'GOOD', 'WITH', 'ME'],
            'WALK': ['NOW', 'PLEASE', 'OUTSIDE', 'WITH', 'ME', 'FAST'],
            'RUN': ['NOW', 'PLEASE', 'FAST', 'QUICK', 'AWAY', 'HERE'],
            'SIT': ['DOWN', 'HERE', 'PLEASE', 'NOW', 'CHAIR', 'COMFORTABLE'],
            'STAND': ['UP', 'HERE', 'PLEASE', 'NOW', 'TALL', 'STRAIGHT'],
            'WORK': ['NOW', 'PLEASE', 'HARD', 'GOOD', 'JOB', 'BUSY'],
            'STUDY': ['NOW', 'PLEASE', 'BOOK', 'HARD', 'GOOD', 'LEARN'],
            'READ': ['BOOK', 'NOW', 'PLEASE', 'GOOD', 'INTERESTING', 'STORY'],
            'WRITE': ['NOW', 'PLEASE', 'LETTER', 'BOOK', 'PAPER', 'PEN'],
            'TALK': ['NOW', 'PLEASE', 'WITH', 'ME', 'YOU', 'LOUD', 'QUIET'],
            'LISTEN': ['NOW', 'PLEASE', 'TO', 'ME', 'YOU', 'MUSIC', 'QUIET'],
            'SEE': ['YOU', 'ME', 'THIS', 'THAT', 'GOOD', 'BAD', 'CLEAR'],
            'HEAR': ['YOU', 'ME', 'THIS', 'THAT', 'GOOD', 'BAD', 'LOUD', 'QUIET'],
            'FEEL': ['GOOD', 'BAD', 'HAPPY', 'SAD', 'HOT', 'COLD', 'SOFT', 'HARD'],
            'SMELL': ['GOOD', 'BAD', 'SWEET', 'SOUR', 'FLOWER', 'FOOD'],
            'TASTE': ['GOOD', 'BAD', 'SWEET', 'SOUR', 'SALTY', 'BITTER', 'HOT', 'COLD']
        }

        # Letter-to-word mapping for dynamic word formation
        self.letter_to_words = {
            'A': ['AM', 'AND', 'ARE', 'AS', 'AT', 'AWAY', 'ALL'],
            'B': ['BE', 'BY', 'BUT', 'BAD', 'BIG', 'BED', 'BOOK', 'BOY'],
            'C': ['CAN', 'COME', 'CALL', 'CAR', 'CAT', 'COLD', 'COOK'],
            'D': ['DO', 'DID', 'DAY', 'DOG', 'DRINK', 'DOCTOR', 'DOWN'],
            'E': ['EAT', 'EYE', 'EAR', 'END', 'EVEN', 'EVER', 'EVERY'],
            'F': ['FOR', 'FROM', 'FEEL', 'FOOD', 'FIRE', 'FAST', 'FINE'],
            'G': ['GO', 'GOOD', 'GET', 'GIVE', 'GIRL', 'GAME', 'GREAT'],
            'H': ['HE', 'HER', 'HERE', 'HELP', 'HOME', 'HOT', 'HAPPY', 'HELLO', 'HAT', 'HARM'],
            'I': ['I', 'IN', 'IS', 'IT', 'IF', 'INTO', 'ITS'],
            'J': ['JUST', 'JOB', 'JUMP', 'JOIN'],
            'K': ['KNOW', 'KEEP', 'KIND', 'KING'],
            'L': ['LIKE', 'LOVE', 'LIVE', 'LONG', 'LITTLE', 'LOOK', 'LISTEN'],
            'M': ['ME', 'MY', 'MAN', 'MAKE', 'MANY', 'MAY', 'MOTHER', 'MUSIC'],
            'N': ['NO', 'NOT', 'NOW', 'NEW', 'NAME', 'NEED', 'NICE', 'NIGHT'],
            'O': ['ON', 'OR', 'OF', 'OUT', 'ONE', 'ONLY', 'OPEN', 'OVER'],
            'P': ['PUT', 'PLAY', 'PLEASE', 'PEOPLE', 'PLACE', 'PAIN', 'POLICE'],
            'Q': ['QUIET', 'QUICK', 'QUESTION'],
            'R': ['READ', 'RUN', 'RIGHT', 'RED', 'REST', 'ROOM'],
            'S': ['SEE', 'SHE', 'SO', 'SAY', 'SIT', 'SMALL', 'STOP', 'STUDY'],
            'T': ['THE', 'TO', 'THIS', 'THAT', 'TIME', 'TAKE', 'TALK', 'THANK'],
            'U': ['UP', 'USE', 'UNDER', 'UNTIL'],
            'V': ['VERY', 'VOICE', 'VISIT'],
            'W': ['WE', 'WAS', 'WATER', 'WAY', 'WELL', 'WHAT', 'WHEN', 'WHERE', 'WHY', 'WITH', 'WORK', 'WALK', 'WANT', 'WILL', 'WATCH'],
            'X': ['EXTRA'],
            'Y': ['YOU', 'YES', 'YET', 'YOUR', 'YOUNG'],
            'Z': ['ZERO']
        }

        # Common complete words that should be recognized as complete words
        self.complete_words = {
            'HELLO', 'HELP', 'WATER', 'NEED', 'WANT', 'PLEASE', 'THANK', 'YOU',
            'GOOD', 'BAD', 'YES', 'NO', 'OKAY', 'SORRY', 'EXCUSE', 'WAIT',
            'COME', 'GO', 'STOP', 'EAT', 'DRINK', 'SLEEP', 'PLAY', 'WORK',
            'STUDY', 'READ', 'WRITE', 'TALK', 'LISTEN', 'SEE', 'HEAR', 'FEEL',
            'FIRE', 'POLICE', 'AMBULANCE', 'DOCTOR', 'HOSPITAL', 'EMERGENCY',
            'ACCIDENT', 'THIEF', 'PAIN', 'MEDICINE', 'HURT', 'SICK', 'TIRED',
            'HUNGRY', 'THIRSTY', 'LIKE', 'LOVE', 'HATE', 'RUN', 'WALK', 'SIT',
            'STAND', 'WORK', 'STUDY', 'READ', 'WRITE', 'TALK', 'LISTEN'
        }
        
        # Emergency-specific suggestions (higher priority)
        self.emergency_suggestions = {
            'HELP': ['EMERGENCY', 'URGENT', 'NOW', 'QUICK', 'DANGER'],
            'FIRE': ['HELP', 'CALL', 'POLICE', 'AMBULANCE', 'DANGER', 'SMOKE'],
            'ACCIDENT': ['HELP', 'AMBULANCE', 'POLICE', 'INJURY', 'EMERGENCY'],
            'THIEF': ['POLICE', 'HELP', 'EMERGENCY', 'CALL', 'CRIME'],
            'POLICE': ['CALL', 'NOW', 'HELP', 'EMERGENCY', 'CRIME'],
            'AMBULANCE': ['CALL', 'NOW', 'HELP', 'EMERGENCY', 'INJURY'],
            'DOCTOR': ['NOW', 'HELP', 'HOSPITAL', 'EMERGENCY', 'URGENT'],
            'EMERGENCY': ['HELP', 'NOW', 'CALL', 'URGENT', 'DANGER']
        }
    
    def find_matching_patterns(self, gesture_sequence: List[str]) -> List[Tuple[str, str, float]]:
        """
        Find matching patterns in the gesture sequence.
        Returns list of (category, pattern_name, confidence) tuples.
        """
        matches = []
        gestures_upper = [g.upper() for g in gesture_sequence]
        
        for category, patterns in self.patterns.items():
            for pattern_name, required_gestures in patterns.items():
                # Check if all required gestures are present
                if all(gesture in gestures_upper for gesture in required_gestures):
                    # Calculate confidence based on how many gestures match
                    confidence = len(required_gestures) / len(gestures_upper) if gestures_upper else 0
                    matches.append((category, pattern_name, confidence))
        
        # Sort by confidence (highest first)
        matches.sort(key=lambda x: x[2], reverse=True)
        return matches
    
    def generate_sentence(self, gesture_sequence: List[str]) -> str:
        """
        Generate a natural language sentence from gesture sequence.
        """
        if not gesture_sequence:
            return ""

        # Check for emergency patterns first
        if self.is_emergency_gesture(gesture_sequence):
            return self._generate_emergency_sentence(gesture_sequence)

        # Find matching patterns
        matches = self.find_matching_patterns(gesture_sequence)

        if matches:
            # Use the highest confidence match
            category, pattern_name, confidence = matches[0]

            # Get the template for this pattern
            if category in self.templates and pattern_name in self.templates[category]:
                return self.templates[category][pattern_name]

        # Try dynamic word formation from letter sequences
        dynamic_sentence = self._form_words_from_letters(gesture_sequence)
        if dynamic_sentence and dynamic_sentence != " ".join(gesture_sequence):
            return self._add_punctuation(dynamic_sentence)

        # If no patterns match and dynamic formation doesn't help, create a simple sentence
        return self._create_simple_sentence(gesture_sequence)
    
    def _create_simple_sentence(self, gesture_sequence: List[str]) -> str:
        """
        Create a simple sentence when no patterns match.
        """
        if not gesture_sequence:
            return ""
        
        # Clean up the gestures
        cleaned_gestures = []
        for gesture in gesture_sequence:
            if gesture and gesture.strip():
                cleaned_gestures.append(gesture.strip())
        
        if not cleaned_gestures:
            return ""
        
        # Join gestures with spaces
        sentence = " ".join(cleaned_gestures)
        
        # Add appropriate punctuation
        sentence = self._add_punctuation(sentence)
        
        return sentence
    
    def _add_punctuation(self, sentence: str) -> str:
        """
        Add appropriate punctuation to a sentence.
        """
        sentence = sentence.strip()
        if not sentence:
            return sentence
        
        # Check for emergency words
        emergency_words = ['EMERGENCY', 'HELP', 'FIRE', 'POLICE', 'AMBULANCE']
        if any(word in sentence.upper() for word in emergency_words):
            if not sentence.endswith('!'):
                sentence += "!"
        # Check for question words
        elif any(word in sentence.upper() for word in ['WHERE', 'HOW', 'WHAT', 'WHEN', 'WHY', 'CAN', 'DO', 'IS', 'ARE']):
            if not sentence.endswith('?'):
                sentence += "?"
        # Default to period
        else:
            if not sentence.endswith(('.', '!', '?')):
                sentence += "."
        
        return sentence
    
    def get_word_suggestions(self, current_gestures: List[str], max_suggestions: int = 5) -> List[str]:
        """
        Get word suggestions based on current gesture sequence.
        """
        if not current_gestures:
            return []
        
        # Get suggestions based on the last gesture
        last_gesture = current_gestures[-1].upper() if current_gestures else ""
        suggestions = self.word_suggestions.get(last_gesture, [])
        
        # Add general suggestions
        general_suggestions = ['PLEASE', 'THANK', 'YOU', 'YES', 'NO', 'GOOD', 'BAD', 'HELLO', 'HELP']
        for suggestion in general_suggestions:
            if suggestion not in suggestions:
                suggestions.append(suggestion)
        
        # Remove duplicates and limit results
        unique_suggestions = list(dict.fromkeys(suggestions))
        return unique_suggestions[:max_suggestions]
    
    def is_emergency_gesture(self, gesture_sequence: List[str]) -> bool:
        """
        Check if the gesture sequence indicates an emergency.
        """
        emergency_gestures = ['EMERGENCY', 'HELP', 'FIRE', 'POLICE', 'AMBULANCE']
        gestures_upper = [g.upper() for g in gesture_sequence]
        return any(gesture in gestures_upper for gesture in emergency_gestures)
    
    def get_emergency_priority(self, gesture_sequence: List[str]) -> int:
        """
        Get emergency priority level (0 = no emergency, 1-5 = increasing priority).
        """
        if not self.is_emergency_gesture(gesture_sequence):
            return 0
        
        gestures_upper = [g.upper() for g in gesture_sequence]
        
        # High priority emergency words
        if any(word in gestures_upper for word in ['FIRE', 'AMBULANCE']):
            return 5
        elif any(word in gestures_upper for word in ['EMERGENCY', 'POLICE']):
            return 4
        elif 'HELP' in gestures_upper:
            return 3
        
        return 1
    
    def add_gesture_with_timing(self, gesture: str):
        """Add a gesture with timestamp for better timing control"""
        current_time = time.time()
        self.last_gesture_time = current_time
        
        # Add to buffer with timestamp
        self.gesture_buffer.append((gesture, current_time))
        
        # Update word timestamps
        self.word_timestamps[gesture] = current_time
    
    def get_active_gestures(self) -> List[str]:
        """Get gestures that are still within display duration"""
        current_time = time.time()
        active_gestures = []
        
        for gesture, timestamp in self.gesture_buffer:
            if current_time - timestamp <= self.word_display_duration:
                active_gestures.append(gesture)
        
        return active_gestures
    
    def clear_old_gestures(self):
        """Clear gestures that have exceeded display duration"""
        current_time = time.time()
        self.gesture_buffer = deque([
            (gesture, timestamp) for gesture, timestamp in self.gesture_buffer
            if current_time - timestamp <= self.sentence_timeout
        ], maxlen=10)
    
    def should_clear_sentence(self) -> bool:
        """Check if sentence should be cleared due to timeout"""
        current_time = time.time()
        return current_time - self.last_gesture_time > self.sentence_timeout
    
    def get_enhanced_word_suggestions(self, current_gestures: List[str], max_suggestions: int = 5) -> List[str]:
        """Get enhanced word suggestions based on current context"""
        if not current_gestures:
            return []

        suggestions = []
        last_gesture = current_gestures[-1].upper() if current_gestures else ""

        # Check for emergency context first
        if self.is_emergency_gesture(current_gestures):
            emergency_suggestions = self.emergency_suggestions.get(last_gesture, [])
            suggestions.extend(emergency_suggestions[:3])  # Prioritize emergency suggestions

        # Check if we're building a word from letters
        current_word_being_typed = self._get_current_word_being_typed(current_gestures)

        if current_word_being_typed:
            # Suggest word completions for the current partial word
            word_completions = self._find_words_starting_with(current_word_being_typed)
            suggestions.extend(word_completions[:3])  # Prioritize word completions

        # Add regular suggestions based on last gesture
        regular_suggestions = self.word_suggestions.get(last_gesture, [])
        suggestions.extend(regular_suggestions)

        # Add context-based suggestions based on the full sequence
        if len(current_gestures) > 1:
            # Look for common patterns and suggest next words
            sequence_text = ' '.join(current_gestures).upper()

            if 'I' in sequence_text and not current_word_being_typed:
                suggestions.extend(['NEED', 'WANT', 'AM', 'HAVE', 'FEEL'])
            if 'WHERE' in sequence_text and not current_word_being_typed:
                suggestions.extend(['IS', 'ARE', 'THE', 'TOILET', 'WATER', 'DOCTOR'])
            if 'HOW' in sequence_text and not current_word_being_typed:
                suggestions.extend(['ARE', 'YOU', 'DOING', 'MUCH', 'OLD'])
            if 'THANK' in sequence_text and not current_word_being_typed:
                suggestions.extend(['YOU', 'VERY', 'MUCH'])

        # Remove duplicates and limit results
        unique_suggestions = list(dict.fromkeys(suggestions))
        return unique_suggestions[:max_suggestions]

    def _get_current_word_being_typed(self, gesture_sequence: List[str]) -> str:
        """Get the current word being typed from letter sequence"""
        if not gesture_sequence:
            return ""

        # Look at the last few gestures to see if they're single letters
        recent_gestures = gesture_sequence[-5:]  # Look at last 5 gestures
        current_word = ""

        for gesture in reversed(recent_gestures):
            gesture_upper = gesture.upper()
            if len(gesture_upper) == 1 and gesture_upper.isalpha():
                current_word = gesture_upper + current_word
            else:
                # Stop if we hit a complete word
                break

        return current_word
    
    def generate_meaningful_sentence(self, gesture_sequence: List[str]) -> str:
        """Generate more meaningful sentences with better context awareness"""
        if not gesture_sequence:
            return ""
        
        # Clear old gestures first
        self.clear_old_gestures()
        
        # Check for emergency patterns first
        if self.is_emergency_gesture(gesture_sequence):
            return self._generate_emergency_sentence(gesture_sequence)
        
        # Find matching patterns
        matches = self.find_matching_patterns(gesture_sequence)
        
        if matches:
            # Use the highest confidence match
            category, pattern_name, confidence = matches[0]
            
            if category in self.templates and pattern_name in self.templates[category]:
                return self.templates[category][pattern_name]
        
        # Generate contextual sentence
        return self._generate_contextual_sentence(gesture_sequence)
    
    def _generate_emergency_sentence(self, gesture_sequence: List[str]) -> str:
        """Generate emergency-specific sentences"""
        gestures_upper = [g.upper() for g in gesture_sequence]
        
        # High priority emergency words
        if any(word in gestures_upper for word in ['FIRE', 'AMBULANCE']):
            return "🚨 EMERGENCY! Fire or medical emergency detected! 🚨"
        elif any(word in gestures_upper for word in ['ACCIDENT', 'INJURY']):
            return "🚨 EMERGENCY! Accident or injury detected! 🚨"
        elif any(word in gestures_upper for word in ['THIEF', 'POLICE']):
            return "🚨 EMERGENCY! Security threat detected! 🚨"
        elif 'HELP' in gestures_upper:
            return "🚨 EMERGENCY! Help needed immediately! 🚨"
        else:
            return "🚨 EMERGENCY detected! Immediate assistance required! 🚨"
    
    def _generate_contextual_sentence(self, gesture_sequence: List[str]) -> str:
        """Generate contextual sentences based on gesture patterns"""
        if not gesture_sequence:
            return ""

        # Clean up gestures
        cleaned_gestures = []
        for gesture in gesture_sequence:
            if gesture and gesture.strip():
                cleaned_gestures.append(gesture.strip())

        if not cleaned_gestures:
            return ""

        # Try dynamic word formation first
        dynamic_sentence = self._form_words_from_letters(cleaned_gestures)
        if dynamic_sentence and dynamic_sentence != " ".join(cleaned_gestures):
            return self._add_punctuation(dynamic_sentence)

        # Create sentence with better grammar
        sentence = " ".join(cleaned_gestures)

        # Add contextual improvements
        if len(cleaned_gestures) == 1:
            # Single word - add context
            word = cleaned_gestures[0].upper()
            if word in ['WATER', 'FOOD', 'HELP', 'DOCTOR']:
                sentence = f"I need {word.lower()}"
            elif word in ['THANK', 'THANKS']:
                sentence = "Thank you"
            elif word in ['YES', 'NO']:
                sentence = word.title()

        # Add appropriate punctuation
        sentence = self._add_punctuation(sentence)

        return sentence

    def _form_words_from_letters(self, gesture_sequence: List[str]) -> str:
        """Form words from letter sequences and complete partial words"""
        if not gesture_sequence:
            return ""

        # Convert to uppercase for processing
        letters = [g.upper() for g in gesture_sequence]

        # Try to identify word boundaries and complete partial words
        words = []
        current_word = ""

        for letter in letters:
            # Check if this is a single letter that could start/complete a word
            if len(letter) == 1:
                current_word += letter

                # Check if current_word is a complete word
                if current_word in self.complete_words:
                    words.append(current_word)
                    current_word = ""
                else:
                    # Try to find matching words for the current sequence
                    possible_words = self._find_words_starting_with(current_word)

                    if possible_words:
                        # If we have exact matches, use the most common one
                        exact_matches = [w for w in possible_words if w == current_word]
                        if exact_matches:
                            words.append(exact_matches[0])
                            current_word = ""
                        # If current sequence is a prefix, continue building
                        elif len(possible_words) > 0:
                            continue
                    else:
                        # No matches found, this might be a complete word or start a new word
                        if len(current_word) > 1:
                            # Try to complete the word
                            completed_word = self._complete_partial_word(current_word)
                            if completed_word:
                                words.append(completed_word)
                                current_word = ""
            else:
                # This is already a complete word
                if current_word:
                    completed_word = self._complete_partial_word(current_word)
                    if completed_word:
                        words.append(completed_word)
                    current_word = ""
                words.append(letter)

        # Handle remaining letters in current_word
        if current_word:
            # Check if it's a complete word
            if current_word in self.complete_words:
                words.append(current_word)
            else:
                completed_word = self._complete_partial_word(current_word)
                if completed_word:
                    words.append(completed_word)
                else:
                    words.append(current_word)

        return " ".join(words)

    def _find_words_starting_with(self, prefix: str) -> List[str]:
        """Find words that start with the given prefix"""
        matches = []
        prefix_upper = prefix.upper()

        # Check letter-to-word mapping
        for letter, words in self.letter_to_words.items():
            for word in words:
                if word.upper().startswith(prefix_upper):
                    matches.append(word)

        # Also check word suggestions for context
        for key, suggestions in self.word_suggestions.items():
            for suggestion in suggestions:
                if suggestion.upper().startswith(prefix_upper):
                    matches.append(suggestion)

        return list(set(matches))  # Remove duplicates

    def _complete_partial_word(self, partial_word: str) -> str:
        """Complete a partial word to the most likely full word"""
        if not partial_word:
            return ""

        partial_upper = partial_word.upper()

        # Look for exact matches first
        for letter, words in self.letter_to_words.items():
            if partial_upper in [w.upper() for w in words]:
                return partial_upper

        # Find the best completion
        candidates = self._find_words_starting_with(partial_upper)

        if not candidates:
            return partial_word

        # Return the shortest match (most common words tend to be shorter)
        candidates.sort(key=len)
        return candidates[0]


# Create a global instance
sentence_generator = SentenceGenerator()


def form_sentence_from_gestures(gesture_sequence) -> str:
    """
    Wrapper function for backward compatibility.
    """
    if isinstance(gesture_sequence, deque):
        gesture_sequence = list(gesture_sequence)
    return sentence_generator.generate_sentence(gesture_sequence)


def get_word_suggestions(current_text: List[str], label_classes, max_suggestions: int = 5) -> List[str]:
    """
    Wrapper function for backward compatibility.
    """
    return sentence_generator.get_enhanced_word_suggestions(current_text, max_suggestions)


def is_emergency_gesture(gesture_sequence) -> bool:
    """
    Check if gesture sequence indicates emergency.
    """
    if isinstance(gesture_sequence, deque):
        gesture_sequence = list(gesture_sequence)
    return sentence_generator.is_emergency_gesture(gesture_sequence)


def get_emergency_priority(gesture_sequence) -> int:
    """
    Get emergency priority level.
    """
    if isinstance(gesture_sequence, deque):
        gesture_sequence = list(gesture_sequence)
    return sentence_generator.get_emergency_priority(gesture_sequence)
