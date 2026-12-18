/**
 * Welcome screen shown when no messages exist
 */

import React from 'react';
import { Pill, Shield, Stethoscope, MessageCircle } from 'lucide-react';

interface WelcomeScreenProps {
  onExampleClick?: (example: string) => void;
}

const features = [
  {
    icon: <Pill className="w-6 h-6" />,
    title: 'Drug Information',
    description: 'Get detailed information about medications, indications, and mechanisms of action.',
    examples: [
      'What is metformin used for?',
      'How does lisinopril work?',
    ],
  },
  {
    icon: <Shield className="w-6 h-6" />,
    title: 'Drug Safety',
    description: 'Learn about drug interactions, adverse effects, and contraindications.',
    examples: [
      'What are interactions between warfarin and aspirin?',
      'What are the side effects of metformin?',
    ],
  },
  {
    icon: <Stethoscope className="w-6 h-6" />,
    title: 'Clinical Decision Support',
    description: 'Get dosing recommendations and treatment guidance.',
    examples: [
      'What is the recommended dose of metformin for type 2 diabetes?',
      'What monitoring is needed for warfarin therapy?',
    ],
  },
  {
    icon: <MessageCircle className="w-6 h-6" />,
    title: 'Conversational',
    description: 'Ask follow-up questions and have natural conversations about medical topics.',
    examples: [
      'What can you help me with?',
      'Tell me more about the drug you just mentioned.',
    ],
  },
];

export const WelcomeScreen: React.FC<WelcomeScreenProps> = ({ onExampleClick }) => {
  return (
    <div className="max-w-4xl mx-auto py-8 px-4">
      {/* Header */}
      <div className="text-center mb-10">
        <div className="inline-flex items-center justify-center w-16 h-16 bg-medical rounded-2xl mb-4">
          <svg
            className="w-10 h-10 text-white"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
          >
            <path d="M12 4v16M4 12h16" strokeLinecap="round" />
          </svg>
        </div>
        <h1 className="text-3xl font-bold text-gray-900 mb-2">
          Medical Intelligence Assistant
        </h1>
        <p className="text-lg text-gray-600 max-w-2xl mx-auto">
          AI-powered medical information for healthcare professionals.
          Ask questions about medications, drug interactions, dosing, and more.
        </p>
      </div>

      {/* Features Grid */}
      <div className="grid md:grid-cols-2 gap-6 mb-10">
        {features.map((feature, index) => (
          <div
            key={index}
            className="card p-6 hover:shadow-lg transition-shadow"
          >
            <div className="flex items-start space-x-4">
              <div className="flex-shrink-0 w-12 h-12 bg-medical-light rounded-xl flex items-center justify-center text-medical">
                {feature.icon}
              </div>
              <div className="flex-1">
                <h3 className="font-semibold text-gray-900 mb-1">
                  {feature.title}
                </h3>
                <p className="text-sm text-gray-600 mb-3">
                  {feature.description}
                </p>
                <div className="space-y-1">
                  {feature.examples.map((example, i) => (
                    <button
                      key={i}
                      onClick={() => onExampleClick?.(example)}
                      className="block w-full text-left text-sm text-medical hover:underline"
                    >
                      "{example}"
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Disclaimer */}
      <div className="disclaimer max-w-2xl mx-auto text-center">
        <strong>Important Medical Disclaimer:</strong> This tool provides
        educational information only and should not be considered medical advice.
        Always consult with a qualified healthcare provider for diagnosis,
        treatment, and answers to your medical questions.
      </div>
    </div>
  );
};
